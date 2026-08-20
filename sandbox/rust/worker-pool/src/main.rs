// 练手项目 G：worker-pool —— 并发
//
// 学习要点：
//   - thread::spawn + move 闭包：为什么要求 'static（线程可能活得比调用者久）
//   - mpsc channel：任务分发。Sender 可 clone（多生产者），Receiver 只有一个
//   - 优雅关闭：drop 所有 Sender 后，worker 的 for-in 循环自然结束（recv 返回 None）
//   - Arc<T> / Arc<Mutex<T>>：跨线程共享（对应 C++ shared_ptr）
//   - Send / Sync：编译期线程安全证明，为什么 Rc/RefCell 不行（见底部注释）
//   - AtomicUsize：无锁计数，不需要 Mutex 的场景
//   - Mutex 中毒（poison）：持锁线程 panic 后 lock() 返回 Err，如何恢复数据
//   - thread::scope：借用栈上数据开线程，不需要 Arc / 'static
//
// 场景对齐产品方向：wukong 的目标场景是"单机成百上千个 agent 并发"，
// supervisor 把任务分发给一组执行单元再汇总结果——worker pool 就是
// "任务分发 + 并发执行 + 结果汇总"的最小模型。
//
// C++ 对照：
//   std::thread            → std::thread::spawn（返回 JoinHandle）
//   std::mutex + lock_guard→ std::sync::Mutex + lock().unwrap()（RAII 守卫）
//   shared_ptr<T>          → Arc<T>（原子引用计数）
//   condition_variable     → mpsc::channel（消息传递优先于共享内存）
//
// 用法：
//   cargo run                      # 默认 4 worker / 100 任务
//   cargo run -- 8 500             # 8 worker / 500 任务
//   cargo test                     # 运行底部测试

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;
use std::time::Instant;

// ============================================================
// 任务与结果
// ============================================================

/// 一项待执行的任务：模拟一次 agent 调用
struct Job {
    id: usize,
    /// 模拟 workload：数字越大算得越久
    work: u64,
}

/// 任务完成后的结构化结果
struct JobResult {
    job_id: usize,
    worker_id: usize,
    /// 模拟产出：0..=work 的求和
    output: u64,
}

/// 模拟执行：占用 CPU 一小段时间并返回一个结果
fn execute(job: Job, worker_id: usize) -> JobResult {
    // 真实场景这里是 spawn 进程 / 调 LLM / 跑工具；
    // 学习项目用忙算代替等待，保证测试快速且不依赖时钟精度。
    let mut sum = 0u64;
    for i in 0..=job.work {
        sum = sum.wrapping_add(i);
    }
    JobResult { job_id: job.id, worker_id, output: sum }
}

// ============================================================
// WorkerPool：固定数量 worker + mpsc 任务队列
// ============================================================

/// 池级共享统计：AtomicUsize 免锁自增
struct Stats {
    completed: AtomicUsize,
}

struct WorkerPool {
    /// 任务队列的发送端；drop 它即触发优雅关闭
    jobs: Option<mpsc::Sender<Job>>,
    workers: Vec<thread::JoinHandle<()>>,
    stats: Arc<Stats>,
}

impl WorkerPool {
    /// 启动 n 个 worker，空闲时阻塞在任务队列上等待 Job
    fn new(n: usize, results: mpsc::Sender<JobResult>) -> WorkerPool {
        // Receiver 不能 clone（mpsc = multi-producer single-consumer），
        // 所以包进 Arc<Mutex<..>> 让每个 worker 都能从中取任务。
        let (tx, rx) = mpsc::channel::<Job>();
        let rx = Arc::new(Mutex::new(rx));
        let stats = Arc::new(Stats { completed: AtomicUsize::new(0) });

        let workers = (0..n)
            .map(|worker_id| {
                let rx = Arc::clone(&rx);
                let stats = Arc::clone(&stats);
                let results = results.clone(); // Sender 可 clone：多生产者
                // move：把上面四样东西的所有权/共享权搬进线程（满足 'static）
                thread::spawn(move || {
                    loop {
                        // lock 拿到队列 → recv 取任务，两步都在 guard 生命周期内
                        let job = {
                            let guard = rx.lock().unwrap();
                            guard.recv()
                        }; // guard 在此 drop，其他 worker 才能取任务
                        match job {
                            Ok(job) => {
                                let result = execute(job, worker_id);
                                stats.completed.fetch_add(1, Ordering::Relaxed);
                                // 结果通道的接收端若已被 drop，说明没人要结果了
                                if results.send(result).is_err() {
                                    break;
                                }
                            }
                            // 所有 Sender 都已 drop：队列关闭，worker 退出
                            Err(_) => break,
                        }
                    }
                })
            })
            .collect();

        WorkerPool { jobs: Some(tx), workers, stats }
    }

    fn submit(&self, job: Job) {
        // unwrap：接收端（rx）由 worker 们持有，比发送端活得久
        self.jobs.as_ref().unwrap().send(job).unwrap();
    }

    /// 优雅关闭：drop 任务发送端 → worker 逐个退出 → join 等待收尾
    fn shutdown(mut self) -> usize {
        self.jobs = None; // 显式 drop 发送端（字段 drop 也行，这里看得更清楚）
        let completed = self.stats.completed.load(Ordering::Relaxed);
        for w in self.workers {
            // join 返回 Result：worker 线程 panic 时这里是 Err
            if w.join().is_err() {
                eprintln!("worker 线程 panic");
            }
        }
        completed
    }
}

// ============================================================
// thread::scope：借用栈上数据，无需 Arc / 'static
// ============================================================

/// 把数据分片，每个线程借用一个切片求和，最后合并。
/// scope 保证所有线程在返回前 join，所以允许借用局部变量。
fn parallel_sum(data: &[u64], threads: usize) -> u64 {
    let chunk = (data.len() + threads - 1) / threads;
    thread::scope(|s| {
        let handles: Vec<_> = data
            .chunks(chunk)
            .map(|piece| s.spawn(move || piece.iter().sum::<u64>()))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).sum()
    })
}

// ============================================================
// main：跑一次模拟并输出吞吐
// ============================================================

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n_workers = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(4);
    let n_jobs = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(100);

    let (tx, rx) = mpsc::channel::<JobResult>();
    let pool = WorkerPool::new(n_workers, tx);

    let start = Instant::now();
    for id in 0..n_jobs {
        pool.submit(Job { id, work: 20_000 + (id % 97) as u64 * 300 });
    }

    let mut outputs = Vec::with_capacity(n_jobs);
    for _ in 0..n_jobs {
        let r = rx.recv().expect("结果通道不应提前关闭");
        outputs.push(r);
    }
    let elapsed = start.elapsed();

    let completed = pool.shutdown();
    assert_eq!(completed, n_jobs);
    assert_eq!(outputs.len(), n_jobs);

    let per_worker: Vec<usize> = (0..n_workers)
        .map(|w| outputs.iter().filter(|r| r.worker_id == w).count())
        .collect();
    println!(
        "{} 个 worker 完成 {} 个任务，耗时 {:?}，吞吐 {:.0} 任务/秒",
        n_workers,
        n_jobs,
        elapsed,
        n_jobs as f64 / elapsed.as_secs_f64()
    );
    println!("各 worker 完成数: {:?}（调度不保证均匀，但无人空闲）", per_worker);
}

// ============================================================
// 测试
// ============================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn run_pool(n_workers: usize, n_jobs: usize) -> (Vec<JobResult>, usize) {
        let (tx, rx) = mpsc::channel();
        let pool = WorkerPool::new(n_workers, tx);
        for id in 0..n_jobs {
            pool.submit(Job { id, work: 10_000 });
        }
        let mut results = Vec::with_capacity(n_jobs);
        for _ in 0..n_jobs {
            results.push(rx.recv().unwrap());
        }
        let completed = pool.shutdown();
        (results, completed)
    }

    #[test]
    fn test_every_job_executed_exactly_once() {
        let (results, completed) = run_pool(4, 200);
        assert_eq!(completed, 200);
        let ids: HashSet<usize> = results.iter().map(|r| r.job_id).collect();
        assert_eq!(ids.len(), 200, "每个任务恰好执行一次，无丢失无重复");
    }

    #[test]
    fn test_single_worker_processes_all() {
        let (results, completed) = run_pool(1, 50);
        assert_eq!(completed, 50);
        assert!(results.iter().all(|r| r.worker_id == 0));
    }

    #[test]
    fn test_graceful_shutdown_via_sender_drop() {
        // 不提交任何任务，直接关闭：worker 应立即退出而非死等
        let (tx, _rx) = mpsc::channel();
        let pool = WorkerPool::new(8, tx);
        let completed = pool.shutdown();
        assert_eq!(completed, 0);
    }

    #[test]
    fn test_result_output_matches_serial() {
        // 并行结果与串行执行一致（模拟执行是确定性的）
        let (results, _) = run_pool(3, 30);
        let mut by_id: Vec<(usize, u64)> =
            results.iter().map(|r| (r.job_id, r.output)).collect();
        by_id.sort();
        for (idx, (job_id, output)) in by_id.into_iter().enumerate() {
            assert_eq!(job_id, idx);
            let expect = execute(Job { id: idx, work: 10_000 }, 0).output;
            assert_eq!(output, expect);
        }
    }

    #[test]
    fn test_parallel_sum_matches_serial() {
        let data: Vec<u64> = (0..10_000).collect();
        assert_eq!(parallel_sum(&data, 4), data.iter().sum::<u64>());
        // 线程数超过数据量也应正确（chunks 自动处理空片）
        assert_eq!(parallel_sum(&data, 64), data.iter().sum::<u64>());
    }

    #[test]
    fn test_mutex_poison_recovery() {
        let shared = Arc::new(Mutex::new(vec![1, 2, 3]));

        // 持锁线程 panic → 锁"中毒"，后续 lock() 返回 Err(PoisonError)
        let victim = Arc::clone(&shared);
        let _ = thread::spawn(move || {
            let _g = victim.lock().unwrap();
            panic!("持锁 panic");
        })
        .join();

        let err = shared.lock().unwrap_err();
        assert!(matches!(err, PoisonError { .. }));
        // 恢复策略：数据本身通常是完整的，取出继续用（wukong 场景下常见选择）
        // into_inner() 交还 MutexGuard（锁已视为放弃），解引用拿到内部数据
        let data = err.into_inner();
        assert_eq!(*data, vec![1, 2, 3]);
    }

    // 编译期断言（不运行）：常用类型是否满足 Send / Sync。
    // 这两个是 auto trait，编译器根据字段自动推导——
    // 含 raw pointer / Rc / RefCell 的类型会推导失败。
    fn assert_send<T: Send>() {}
    fn assert_sync<T: Sync>() {}
    #[allow(dead_code)]
    fn compile_time_only() {
        assert_send::<thread::JoinHandle<()>>();
        assert_send::<mpsc::Sender<JobResult>>();
        assert_sync::<Mutex<mpsc::Receiver<Job>>>();
        assert_send::<Arc<Mutex<mpsc::Receiver<Job>>>>();
        assert_send::<Arc<Stats>>();
        // 以下两类是经典反例，取消注释即编译失败：
        // assert_send::<std::rc::Rc<i32>>();          // Rc 非 Send：非原子引用计数
        // assert_sync::<std::cell::RefCell<i32>>();   // RefCell 非 Sync：运行期借用检查非线程安全
        // 对照：Arc 使共享成为可能，Mutex 使"共享可变"成为可能：
        // assert_send::<Arc<Mutex<Vec<u8>>>>();       // ✓（上面已验证同构类型）
    }
}
