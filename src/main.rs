use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{BufRead, BufReader, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};
#[cfg(not(windows))]
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Status {
    Pass,
    Fail,
    Unsupported,
    Na,
    Unrun,
}

impl Status {
    fn text(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Fail => "FAIL",
            Self::Unsupported => "UNSUPPORTED",
            Self::Na => "N/A",
            Self::Unrun => "UNRUN",
        }
    }

    fn scored(self) -> bool {
        matches!(self, Self::Pass | Self::Fail | Self::Unsupported)
    }
}

struct Check {
    category: String,
    title: String,
    status: Status,
    detail: String,
    duration_ms: u128,
}

struct Outcome {
    status: Status,
    detail: String,
}

impl Outcome {
    fn new(status: Status, detail: impl Into<String>) -> Self {
        Self {
            status,
            detail: detail.into(),
        }
    }
}

#[derive(Clone, Copy)]
struct Progress {
    index: usize,
    total: usize,
    category: &'static str,
    title: &'static str,
    check_started: Instant,
    seconds_per_check: f64,
}

#[derive(Clone)]
struct FinishedRow {
    category: String,
    title: String,
    status: Status,
}

#[derive(Clone)]
struct LiveUi {
    interactive: bool,
    started: Instant,
    total: usize,
    mode: &'static str,
    sdk_root: String,
    progress: Option<Progress>,
    inner_percent: f64,
    message: String,
    finished: Vec<FinishedRow>,
}

static LIVE_UI: OnceLock<Mutex<LiveUi>> = OnceLock::new();
static LIVE_UI_STOP: AtomicBool = AtomicBool::new(false);
static RUN_LOG: OnceLock<Mutex<Vec<String>>> = OnceLock::new();

#[derive(Clone, Copy)]
enum Kind {
    HostOs,
    HostArch,
    SystemMemory,
    CpuConcurrency,
    RustToolchain,
    PythonEnvironment,
    SdkPackages,
    HipCompiler,
    HipBackendBuild,
    HipInfo,
    Hip(&'static str),
    Library(&'static str),
    LibrarySymbol(&'static str, &'static str),
    AiFrameworks,
    LlamaBackend,
    ModelInference,
    WindowsAiLibraries,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Select,
    Light,
    Normal,
    Heavy,
}

struct Task {
    category: &'static str,
    title: &'static str,
    kind: Kind,
}

struct Options {
    sdk_root: PathBuf,
    output_dir: PathBuf,
    json_path: Option<PathBuf>,
    report_path: Option<PathBuf>,
    mode: Mode,
    model: Option<PathBuf>,
    show_help: bool,
}

struct CommandOutput {
    code: Option<i32>,
    stdout: String,
    stderr: String,
    timed_out: bool,
}

const CATEGORY_WEIGHTS: [(&str, f64); 10] = [
    ("Environment", 9.0),
    ("System Resources", 5.0),
    ("GPU / Runtime", 18.0),
    ("Compatibility", 8.0),
    ("Memory", 15.0),
    ("Compute / Precision", 15.0),
    ("Parallel Features", 10.0),
    ("Performance", 8.0),
    ("ROCm Libraries", 7.0),
    ("AI Inference", 5.0),
];

static EMBEDDED_HIP_BACKEND: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/check-rocm-hip.bin"));
static TEMP_HIP_BACKEND: OnceLock<Result<PathBuf, String>> = OnceLock::new();

fn parse_options() -> Result<Options, String> {
    let mut args = env::args().skip(1);
    let mut sdk_root = env::var_os("ROCM_TEST_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"C:\ROCm-Test"));
    let mut output_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("reports");
    let mut json_path = None;
    let mut report_path = None;
    let mut mode = Mode::Select;
    let mut model = None;
    let mut show_help = false;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--all" | "--heavy" => mode = Mode::Heavy,
            "--normal" => mode = Mode::Normal,
            "--fast" | "--light" => mode = Mode::Light,
            "--sdk-root" => sdk_root = PathBuf::from(args.next().ok_or("--sdk-root needs a path")?),
            "--output-dir" => {
                output_dir = PathBuf::from(args.next().ok_or("--output-dir needs a path")?)
            }
            "--json" => json_path = Some(PathBuf::from(args.next().ok_or("--json needs a path")?)),
            "--report" => {
                report_path = Some(PathBuf::from(args.next().ok_or("--report needs a path")?))
            }
            "--model" => {
                model = Some(PathBuf::from(
                    args.next().ok_or("--model needs a local model path")?,
                ))
            }
            "--help" | "-h" => show_help = true,
            other => return Err(format!("unknown option: {other}")),
        }
    }
    Ok(Options {
        sdk_root,
        output_dir,
        json_path,
        report_path,
        mode,
        model,
        show_help,
    })
}

fn print_help() {
    println!(
        "check-rocm: Windows ROCm/HIP diagnostic for Radeon 780M (gfx1103)\n\
Usage: run.bat [--light|--normal|--heavy] [--sdk-root PATH] [--output-dir PATH]\n\
               [--json PATH] [--report PATH] [--model LOCAL_GGUF]\n\
\n\
No mode argument opens the selection menu; non-interactive runs use normal.\n\
--light     Run 35 quick checks; remaining checks show UNRUN.\n\
--normal    Run the standard 65 checks (default).\n\
--heavy     Run all 102 checks, including additional bounded diagnostics.\n\
--sdk-root  ROCm Python SDK root (default: C:\\ROCm-Test).\n\
--model     Optional local GGUF model for a short llama.cpp HIP inference check.\n\
             No model is downloaded. Models larger than 2 GiB are not run.\n\
--json      Override the JSON report path.\n\
--report    Override the Markdown report path.\n\
--output-dir Default report folder is <project>\\reports."
    );
}

fn choose_mode() -> Mode {
    if !std::io::stdin().is_terminal() {
        return Mode::Normal;
    }
    println!("\n実行モードを選択してください:");
    println!("  1) 重い  — 102項目");
    println!("  2) 通常  — 65項目 (既定)");
    println!("  3) 軽い  — 35項目");
    loop {
        print!("選択 [2]: ");
        let _ = std::io::stdout().flush();
        let mut choice = String::new();
        if std::io::stdin().read_line(&mut choice).is_err() {
            return Mode::Normal;
        }
        match choice.trim() {
            "1" => return Mode::Heavy,
            "" | "2" => return Mode::Normal,
            "3" => return Mode::Light,
            _ => println!("1、2、3のいずれかを選んでください。"),
        }
    }
}

#[cfg(windows)]
fn wait_for_key_if_interactive(checks: &[Check]) {
    if !std::io::stdin().is_terminal() {
        return;
    }
    print!("\n何かキーを入力して終了してください...（l = 全検証結果と全ログを表示）: ");
    let _ = std::io::stdout().flush();
    let key = unsafe { _getch() };
    if key == b'l' as i32 || key == b'L' as i32 {
        print_check_results(checks);
        print_run_log();
        print!("\nログを確認したら、何かキーを押して終了してください...");
        let _ = std::io::stdout().flush();
        unsafe {
            _getch();
        }
    }
    println!();
}

#[cfg(windows)]
#[repr(C)]
struct MemoryStatusEx {
    length: u32,
    memory_load: u32,
    total_phys: u64,
    avail_phys: u64,
    total_page_file: u64,
    avail_page_file: u64,
    total_virtual: u64,
    avail_virtual: u64,
    avail_extended_virtual: u64,
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    fn GetStdHandle(handle: u32) -> *mut std::ffi::c_void;
    fn GetConsoleMode(handle: *mut std::ffi::c_void, mode: *mut u32) -> i32;
    fn SetConsoleMode(handle: *mut std::ffi::c_void, mode: u32) -> i32;
}

#[cfg(windows)]
fn enable_ansi_console() -> bool {
    const STD_OUTPUT_HANDLE: u32 = (-11_i32) as u32;
    const ENABLE_VIRTUAL_TERMINAL_PROCESSING: u32 = 0x0004;
    unsafe {
        let handle = GetStdHandle(STD_OUTPUT_HANDLE);
        let mut mode = 0;
        !handle.is_null()
            && GetConsoleMode(handle, &mut mode) != 0
            && SetConsoleMode(handle, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0
    }
}

#[cfg(not(windows))]
fn enable_ansi_console() -> bool {
    true
}

#[cfg(windows)]
fn windows_memory_snapshot() -> Result<(u64, u64), String> {
    let mut status = MemoryStatusEx {
        length: std::mem::size_of::<MemoryStatusEx>() as u32,
        memory_load: 0,
        total_phys: 0,
        avail_phys: 0,
        total_page_file: 0,
        avail_page_file: 0,
        total_virtual: 0,
        avail_virtual: 0,
        avail_extended_virtual: 0,
    };
    if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 {
        Err("GlobalMemoryStatusEx failed".to_owned())
    } else {
        Ok((status.total_phys, status.avail_phys))
    }
}

#[cfg(not(windows))]
fn windows_memory_snapshot() -> Result<(u64, u64), String> {
    Err("physical memory snapshot is available only on Windows".to_owned())
}

#[cfg(windows)]
#[link(name = "msvcrt")]
extern "C" {
    fn _getch() -> i32;
}

#[cfg(not(windows))]
fn wait_for_key_if_interactive(checks: &[Check]) {
    if std::io::stdin().is_terminal() {
        print!("\n何かキーを入力して終了してください...（l = 全検証結果と全ログを表示）: ");
        let _ = std::io::stdout().flush();
        let mut key = [0_u8; 1];
        let _ = std::io::stdin().read(&mut key);
        if key[0] == b'l' || key[0] == b'L' {
            print_check_results(checks);
            print_run_log();
            print!("\nログを確認したら、何かキーを押して終了してください...");
            let _ = std::io::stdout().flush();
            let _ = std::io::stdin().read(&mut key);
        }
        println!();
    }
}

fn print_run_log() {
    println!("\n==================== 全ログ ====================");
    if let Some(log) = RUN_LOG.get() {
        for line in log.lock().unwrap_or_else(|error| error.into_inner()).iter() {
            println!("{line}");
        }
    } else {
        println!("ログはありません。");
    }
    println!("================== ログ終わり ==================\n");
}

fn materialize_hip_backend() -> Result<PathBuf, String> {
    TEMP_HIP_BACKEND
        .get_or_init(|| {
            if EMBEDDED_HIP_BACKEND.is_empty() {
                return Err(
                    "HIP backend was not compiled; check that the ROCm venv hipcc is available"
                        .to_owned(),
                );
            }
            let path = env::temp_dir().join(format!("check-rocm-hip-{}.exe", std::process::id()));
            fs::write(&path, EMBEDDED_HIP_BACKEND)
                .map_err(|error| format!("could not unpack the embedded HIP helper: {error}"))?;
            Ok(path)
        })
        .clone()
}

fn cleanup_hip_backend() {
    if let Some(Ok(path)) = TEMP_HIP_BACKEND.get() {
        let _ = fs::remove_file(path);
    }
}

fn make_tasks() -> Vec<Task> {
    let mut tasks = vec![
        Task {
            category: "Environment",
            title: "Windows operating system",
            kind: Kind::HostOs,
        },
        Task {
            category: "Environment",
            title: "64-bit host architecture",
            kind: Kind::HostArch,
        },
        Task {
            category: "Environment",
            title: "Rust and Cargo toolchain",
            kind: Kind::RustToolchain,
        },
        Task {
            category: "Environment",
            title: "ROCm Python virtual environment",
            kind: Kind::PythonEnvironment,
        },
        Task {
            category: "Environment",
            title: "ROCm SDK Python package versions",
            kind: Kind::SdkPackages,
        },
        Task {
            category: "Environment",
            title: "HIP compiler availability",
            kind: Kind::HipCompiler,
        },
        Task {
            category: "System Resources",
            title: "Windows physical memory headroom",
            kind: Kind::SystemMemory,
        },
        Task {
            category: "System Resources",
            title: "Available CPU worker threads",
            kind: Kind::CpuConcurrency,
        },
        Task {
            category: "Compatibility",
            title: "HIP backend compiled for gfx1103",
            kind: Kind::HipBackendBuild,
        },
        Task {
            category: "GPU / Runtime",
            title: "HIP device, architecture, and runtime",
            kind: Kind::Hip("runtime"),
        },
        Task {
            category: "GPU / Runtime",
            title: "GPU execution limits",
            kind: Kind::Hip("device-limits"),
        },
        Task {
            category: "GPU / Runtime",
            title: "Device properties match attribute queries",
            kind: Kind::Hip("device-attributes"),
        },
        Task {
            category: "GPU / Runtime",
            title: "All HIP devices enumerated",
            kind: Kind::Hip("device-inventory"),
        },
        Task {
            category: "GPU / Runtime",
            title: "HIP runtime and driver API versions",
            kind: Kind::Hip("api-versions"),
        },
        Task {
            category: "GPU / Runtime",
            title: "AMD hipInfo system query",
            kind: Kind::HipInfo,
        },
        Task {
            category: "Memory",
            title: "HIP-visible memory snapshot",
            kind: Kind::Hip("memory-info"),
        },
        Task {
            category: "Memory",
            title: "Mode-scaled allocation and transfer",
            kind: Kind::Hip("memory-integrity-light"),
        },
        Task {
            category: "Memory",
            title: "Device pointer address-range query",
            kind: Kind::Hip("pointer-range"),
        },
        Task {
            category: "Memory",
            title: "Repeated device memset pattern verification",
            kind: Kind::Hip("memset-verify"),
        },
        Task {
            category: "Memory",
            title: "Pageable-host bytewise transfer integrity",
            kind: Kind::Hip("pageable-copy"),
        },
        Task {
            category: "Memory",
            title: "Bounded allocation, copy, and readback",
            kind: Kind::Hip("memory-integrity"),
        },
        Task {
            category: "Memory",
            title: "Repeated allocation and free cycles",
            kind: Kind::Hip("allocation-cycles"),
        },
        Task {
            category: "Memory",
            title: "Managed memory host/GPU coherence",
            kind: Kind::Hip("managed-memory"),
        },
        Task {
            category: "Memory",
            title: "Asynchronous H2D/kernel/D2H transfer",
            kind: Kind::Hip("async-copy"),
        },
        Task {
            category: "Memory",
            title: "Pinned mapped host memory",
            kind: Kind::Hip("pinned"),
        },
        Task {
            category: "Memory",
            title: "Pitched 2D transfer integrity",
            kind: Kind::Hip("memcpy-2d"),
        },
        Task {
            category: "Memory",
            title: "Pitched 3D volume transfer integrity",
            kind: Kind::Hip("memcpy-3d"),
        },
        Task {
            category: "Memory",
            title: "Host page registration and mapped access",
            kind: Kind::Hip("host-register"),
        },
        Task {
            category: "Memory",
            title: "Device memory fill patterns",
            kind: Kind::Hip("memory-patterns"),
        },
        Task {
            category: "Memory",
            title: "Odd-sized buffer and tail-boundary access",
            kind: Kind::Hip("boundary-sizes"),
        },
        Task {
            category: "Memory",
            title: "Mixed-size allocation and fill",
            kind: Kind::Hip("allocation-patterns"),
        },
        Task {
            category: "Compute / Precision",
            title: "FP32 arithmetic kernel",
            kind: Kind::Hip("fp32"),
        },
        Task {
            category: "Compute / Precision",
            title: "FP32 dot product with block reduction",
            kind: Kind::Hip("fp32-dot"),
        },
        Task {
            category: "Compute / Precision",
            title: "FP32 AXPY vector transform",
            kind: Kind::Hip("fp32-axpy"),
        },
        Task {
            category: "Compute / Precision",
            title: "32-bit integer bitwise operations",
            kind: Kind::Hip("int32-bitwise"),
        },
        Task {
            category: "Compute / Precision",
            title: "FP64 multiplication kernel",
            kind: Kind::Hip("fp64-multiply"),
        },
        Task {
            category: "Compute / Precision",
            title: "Dynamic shared-memory reduction",
            kind: Kind::Hip("shared-dynamic"),
        },
        Task {
            category: "Compute / Precision",
            title: "Global compare-and-swap atomics",
            kind: Kind::Hip("atomic-cas"),
        },
        Task {
            category: "Compute / Precision",
            title: "FP32 block reduction",
            kind: Kind::Hip("fp32-reduction"),
        },
        Task {
            category: "Compute / Precision",
            title: "Workgroup shared memory and barrier",
            kind: Kind::Hip("shared-memory"),
        },
        Task {
            category: "Compute / Precision",
            title: "FP16 arithmetic kernel",
            kind: Kind::Hip("fp16"),
        },
        Task {
            category: "Compute / Precision",
            title: "BF16 HIP-type arithmetic",
            kind: Kind::Hip("bf16"),
        },
        Task {
            category: "Compute / Precision",
            title: "FP64 arithmetic kernel",
            kind: Kind::Hip("fp64"),
        },
        Task {
            category: "Compute / Precision",
            title: "Global integer atomics",
            kind: Kind::Hip("atomic"),
        },
        Task {
            category: "Compute / Precision",
            title: "Global 64-bit integer atomics",
            kind: Kind::Hip("atomic64"),
        },
        Task {
            category: "Compute / Precision",
            title: "FP32 multiplication",
            kind: Kind::Hip("fp32-multiply"),
        },
        Task {
            category: "Compute / Precision",
            title: "FP32 square-root math",
            kind: Kind::Hip("fp32-sqrt"),
        },
        Task {
            category: "Compute / Precision",
            title: "FP32 fused multiply-add correctness",
            kind: Kind::Hip("fp32-fma"),
        },
        Task {
            category: "Compute / Precision",
            title: "FP16 multiplication",
            kind: Kind::Hip("fp16-multiply"),
        },
        Task {
            category: "Compute / Precision",
            title: "BF16 conversion and round-trip",
            kind: Kind::Hip("bf16-conversion"),
        },
        Task {
            category: "Compute / Precision",
            title: "32-bit integer arithmetic",
            kind: Kind::Hip("int32-arithmetic"),
        },
        Task {
            category: "Compute / Precision",
            title: "64-bit integer arithmetic",
            kind: Kind::Hip("int64-arithmetic"),
        },
        Task {
            category: "Parallel Features",
            title: "32-lane wave shuffle",
            kind: Kind::Hip("wave-shuffle"),
        },
        Task {
            category: "Parallel Features",
            title: "Two-dimensional grid indexing",
            kind: Kind::Hip("grid-2d"),
        },
        Task {
            category: "Parallel Features",
            title: "Three-dimensional grid launch",
            kind: Kind::Hip("launch-3d"),
        },
        Task {
            category: "Parallel Features",
            title: "Three independent non-blocking streams",
            kind: Kind::Hip("streams-three"),
        },
        Task {
            category: "Parallel Features",
            title: "Kernel completion event timing",
            kind: Kind::Hip("event-kernel"),
        },
        Task {
            category: "GPU / Runtime",
            title: "Valid kernel launch error-state APIs",
            kind: Kind::Hip("launch-error-state"),
        },
        Task {
            category: "Parallel Features",
            title: "Independent HIP streams",
            kind: Kind::Hip("streams"),
        },
        Task {
            category: "Parallel Features",
            title: "HIP events and timing",
            kind: Kind::Hip("events"),
        },
        Task {
            category: "Parallel Features",
            title: "Cross-stream event dependency",
            kind: Kind::Hip("stream-event"),
        },
        Task {
            category: "Parallel Features",
            title: "Grid-stride kernel coverage",
            kind: Kind::Hip("grid-stride"),
        },
        Task {
            category: "Parallel Features",
            title: "32-thread workgroup launch",
            kind: Kind::Hip("launch-32"),
        },
        Task {
            category: "Parallel Features",
            title: "64-thread workgroup launch",
            kind: Kind::Hip("launch-64"),
        },
        Task {
            category: "Parallel Features",
            title: "1024-thread workgroup launch",
            kind: Kind::Hip("launch-1024"),
        },
        Task {
            category: "Parallel Features",
            title: "Same-stream kernel ordering",
            kind: Kind::Hip("stream-order"),
        },
        Task {
            category: "Performance",
            title: "Bounded device-to-device bandwidth",
            kind: Kind::Hip("bench-copy"),
        },
        Task {
            category: "Performance",
            title: "Bounded FP32 FMA throughput",
            kind: Kind::Hip("bench-compute"),
        },
        Task {
            category: "Performance",
            title: "Bounded host-to-device bandwidth",
            kind: Kind::Hip("bench-h2d"),
        },
        Task {
            category: "Performance",
            title: "Bounded device-to-host bandwidth",
            kind: Kind::Hip("bench-d2h"),
        },
        Task {
            category: "Performance",
            title: "HIP kernel launch latency",
            kind: Kind::Hip("bench-launch"),
        },
    ];
    for dll in [
        "hipblas.dll",
        "libhipblaslt.dll",
        "rocblas.dll",
        "hipfft.dll",
        "rocfft.dll",
        "hipsparse.dll",
        "rocsparse.dll",
        "hipsolver.dll",
        "rocsolver.dll",
        "hiprand.dll",
        "rocrand.dll",
    ] {
        tasks.push(Task {
            category: "ROCm Libraries",
            title: dll,
            kind: Kind::Library(dll),
        });
    }
    for (dll, symbol, title) in [
        ("hipblas.dll", "hipblasCreate", "hipBLAS handle API export"),
        (
            "rocblas.dll",
            "rocblas_create_handle",
            "rocBLAS handle API export",
        ),
        ("hipfft.dll", "hipfftPlan1d", "hipFFT plan API export"),
        (
            "hiprand.dll",
            "hiprandCreateGenerator",
            "hipRAND generator API export",
        ),
        (
            "libhipblaslt.dll",
            "hipblasLtCreate",
            "hipBLASLt handle API export",
        ),
        ("rocfft.dll", "rocfft_setup", "rocFFT setup API export"),
    ] {
        tasks.push(Task {
            category: "ROCm Libraries",
            title,
            kind: Kind::LibrarySymbol(dll, symbol),
        });
    }
    for (dll, symbol, title) in [
        ("hipblas.dll", "hipblasSgemm", "hipBLAS SGEMM API export"),
        ("rocblas.dll", "rocblas_sgemm", "rocBLAS SGEMM API export"),
        (
            "hipfft.dll",
            "hipfftExecC2C",
            "hipFFT complex execution API export",
        ),
        (
            "hiprand.dll",
            "hiprandGenerateUniform",
            "hipRAND uniform generator API export",
        ),
        (
            "hipsparse.dll",
            "hipsparseCreate",
            "hipSPARSE handle API export",
        ),
        (
            "rocsparse.dll",
            "rocsparse_create_handle",
            "rocSPARSE handle API export",
        ),
        (
            "hipsolver.dll",
            "hipsolverCreate",
            "hipSOLVER handle API export",
        ),
        (
            "rocsolver.dll",
            "rocsolver_create_handle",
            "rocSOLVER handle API export",
        ),
        (
            "hiprand.dll",
            "hiprandGenerateNormal",
            "hipRAND normal generator API export",
        ),
        (
            "rocrand.dll",
            "rocrand_generate_uniform",
            "rocRAND uniform generator API export",
        ),
    ] {
        tasks.push(Task {
            category: "ROCm Libraries",
            title,
            kind: Kind::LibrarySymbol(dll, symbol),
        });
    }
    tasks.extend([
        Task {
            category: "Compatibility",
            title: "Windows HIP AI-stack support",
            kind: Kind::WindowsAiLibraries,
        },
        Task {
            category: "AI Inference",
            title: "Python AI framework inventory",
            kind: Kind::AiFrameworks,
        },
        Task {
            category: "Compatibility",
            title: "llama.cpp HIP device backend",
            kind: Kind::LlamaBackend,
        },
        Task {
            category: "AI Inference",
            title: "Optional local-model inference smoke check",
            kind: Kind::ModelInference,
        },
    ]);
    tasks
}

fn is_light_task(task: &Task) -> bool {
    match task.kind {
        Kind::HostOs
        | Kind::HostArch
        | Kind::SystemMemory
        | Kind::CpuConcurrency
        | Kind::RustToolchain
        | Kind::PythonEnvironment
        | Kind::SdkPackages
        | Kind::HipCompiler
        | Kind::HipBackendBuild
        | Kind::HipInfo
        | Kind::WindowsAiLibraries
        | Kind::AiFrameworks
        | Kind::ModelInference => true,
        Kind::Hip(check) => matches!(
            check,
            "runtime"
                | "device-limits"
                | "device-attributes"
                | "memory-info"
                | "memory-integrity-light"
                | "pointer-range"
                | "memset-verify"
                | "pageable-copy"
                | "managed-memory"
                | "async-copy"
                | "pinned"
                | "fp32"
                | "fp32-dot"
                | "fp32-axpy"
                | "int32-bitwise"
                | "fp64-multiply"
                | "grid-2d"
                | "event-kernel"
                | "fp32-reduction"
                | "fp16"
        ),
        Kind::Library(dll) => matches!(dll, "hipblas.dll" | "rocblas.dll"),
        Kind::LibrarySymbol(_, _) | Kind::LlamaBackend => false,
    }
}

fn is_heavy_only(task: &Task) -> bool {
    match task.kind {
        Kind::Hip(check) => matches!(
            check,
            "device-inventory"
                | "api-versions"
                | "memcpy-2d"
                | "memcpy-3d"
                | "host-register"
                | "memory-patterns"
                | "boundary-sizes"
                | "allocation-patterns"
                | "fp32-multiply"
                | "fp32-sqrt"
                | "fp32-fma"
                | "fp16-multiply"
                | "bf16-conversion"
                | "int32-arithmetic"
                | "int64-arithmetic"
                | "grid-stride"
                | "launch-32"
                | "launch-64"
                | "launch-1024"
                | "streams"
                | "events"
                | "stream-order"
                | "bench-h2d"
                | "bench-d2h"
                | "bench-launch"
        ),
        Kind::LibrarySymbol(dll, symbol) => matches!(
            (dll, symbol),
            ("libhipblaslt.dll", "hipblasLtCreate")
                | ("rocfft.dll", "rocfft_setup")
                | ("hipblas.dll", "hipblasSgemm")
                | ("rocblas.dll", "rocblas_sgemm")
                | ("hipfft.dll", "hipfftExecC2C")
                | ("hiprand.dll", "hiprandGenerateUniform")
                | ("hipsparse.dll", "hipsparseCreate")
                | ("rocsparse.dll", "rocsparse_create_handle")
                | ("hipsolver.dll", "hipsolverCreate")
                | ("rocsolver.dll", "rocsolver_create_handle")
                | ("hiprand.dll", "hiprandGenerateNormal")
                | ("rocrand.dll", "rocrand_generate_uniform")
        ),
        _ => false,
    }
}

fn is_enabled(mode: Mode, task: &Task) -> bool {
    match mode {
        Mode::Select => true,
        Mode::Light => is_light_task(task),
        Mode::Normal => !is_heavy_only(task),
        Mode::Heavy => true,
    }
}

fn main() {
    let mut options = match parse_options() {
        Ok(options) => options,
        Err(error) => {
            eprintln!("{error}\nUse --help for options.");
            std::process::exit(2);
        }
    };
    if options.show_help {
        print_help();
        return;
    }
    if options.mode == Mode::Select {
        options.mode = choose_mode();
    }

    configure_sdk_path(&options.sdk_root);
    let tasks = make_tasks();
    let total = tasks.len();
    let run_count = tasks
        .iter()
        .filter(|task| is_enabled(options.mode, task))
        .count();
    let start = Instant::now();
    let generated = timestamp_utc();
    let ui_handle = start_live_ui(start, run_count, options.mode, &options.sdk_root);

    let mut checks = Vec::with_capacity(total);
    let mut ai_packages = Vec::new();
    let mut llama_has_hip = None;
    let mut progress_index = 0;
    for task in &tasks {
        if !is_enabled(options.mode, task) {
            let detail = match options.mode {
                Mode::Select => unreachable!("selection menu resolves the mode"),
                Mode::Light => "not run in light mode; excluded from score",
                Mode::Normal => "heavy-only check; excluded from score in normal mode",
                Mode::Heavy => unreachable!("heavy mode runs every task"),
            };
            log_event(format!(
                "[UNRUN] {}: {} — {detail}",
                task.category, task.title
            ));
            checks.push(Check {
                category: task.category.to_owned(),
                title: task.title.to_owned(),
                status: Status::Unrun,
                detail: detail.to_owned(),
                duration_ms: 0,
            });
            continue;
        }
        progress_index += 1;
        let elapsed_before = start.elapsed();
        let seconds_per_check = if progress_index > 1 {
            elapsed_before.as_secs_f64() / (progress_index - 1) as f64
        } else {
            1.0
        };
        let progress = Progress {
            index: progress_index,
            total: run_count,
            category: task.category,
            title: task.title,
            check_started: Instant::now(),
            seconds_per_check,
        };
        show_progress(progress, 0.0, "checking");
        let before = Instant::now();
        let outcome = execute_task(
            task,
            &options,
            &mut ai_packages,
            &mut llama_has_hip,
            progress,
        );
        let elapsed = before.elapsed().as_millis();
        show_finished(progress, outcome.status, &outcome.detail);
        checks.push(Check {
            category: task.category.to_owned(),
            title: task.title.to_owned(),
            status: outcome.status,
            detail: outcome.detail,
            duration_ms: elapsed,
        });
    }

    let interactive_ui = LIVE_UI.get().is_some_and(|lock| {
        lock.lock()
            .unwrap_or_else(|error| error.into_inner())
            .interactive
    });
    stop_live_ui(ui_handle, interactive_ui);
    let summary = summarize(&checks);
    let duration = start.elapsed();
    let completed_selected = checks
        .iter()
        .filter(|check| check.status != Status::Unrun)
        .count();
    log_event(format!(
        "Selected checks completed: {completed_selected}/{run_count}; catalog rows: {}/{}",
        checks.len(),
        total
    ));
    print_summary(&summary, &checks, duration, run_count);

    let stamp = generated
        .replace('-', "")
        .replace(':', "")
        .replace('T', "-")
        .replace('Z', "");
    let json_path = options
        .json_path
        .unwrap_or_else(|| options.output_dir.join(format!("rocm-{stamp}.json")));
    let report_path = options
        .report_path
        .unwrap_or_else(|| options.output_dir.join(format!("rocm-{stamp}.md")));
    let json = render_json(&generated, &summary, &checks, duration);
    let markdown = render_markdown(&generated, &summary, &checks, duration);
    let mut report_error = None;
    for (path, content) in [
        (&json_path, json.as_str()),
        (&report_path, markdown.as_str()),
    ] {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                if let Err(error) = fs::create_dir_all(parent) {
                    report_error = Some(format!("could not create {}: {error}", parent.display()));
                    break;
                }
            }
        }
        if let Err(error) = fs::write(path, content) {
            report_error = Some(format!("could not write {}: {error}", path.display()));
            break;
        }
    }
    if let Some(error) = report_error {
        eprintln!("Report output failed: {error}");
        std::process::exit(2);
    }
    println!("JSON: {}", json_path.display());
    println!("Report: {}", report_path.display());
    log_event(format!(
        "Summary: {} / {}",
        summary.rating,
        summary
            .score
            .map(|v| format!("{v:.1}/100"))
            .unwrap_or_else(|| "N/A".to_owned())
    ));
    log_event(format!("JSON report: {}", json_path.display()));
    log_event(format!("Markdown report: {}", report_path.display()));

    cleanup_hip_backend();
    wait_for_key_if_interactive(&checks);

    if summary.fail > 0 {
        std::process::exit(1);
    }
}

fn execute_task(
    task: &Task,
    options: &Options,
    ai_packages: &mut Vec<String>,
    llama_has_hip: &mut Option<bool>,
    progress: Progress,
) -> Outcome {
    match task.kind {
        Kind::HostOs => {
            if cfg!(target_os = "windows") {
                Outcome::new(Status::Pass, format!("Windows {} host", env::consts::ARCH))
            } else {
                Outcome::new(
                    Status::Unsupported,
                    format!("host OS is {}; this build targets Windows", env::consts::OS),
                )
            }
        }
        Kind::HostArch => {
            if env::consts::ARCH == "x86_64" {
                Outcome::new(Status::Pass, "64-bit x86 host")
            } else {
                Outcome::new(
                    Status::Unsupported,
                    format!(
                        "host architecture is {}; HIP SDK expects x86-64",
                        env::consts::ARCH
                    ),
                )
            }
        }
        Kind::SystemMemory => match windows_memory_snapshot() {
            Ok((total, available)) if total > 0 && available <= total => Outcome::new(
                Status::Pass,
                format!(
                    "physical memory: {:.1} GiB total, {:.1} GiB available at check time",
                    total as f64 / (1024.0_f64.powi(3)),
                    available as f64 / (1024.0_f64.powi(3))
                ),
            ),
            Ok(_) => Outcome::new(
                Status::Fail,
                "Windows returned an invalid physical memory snapshot",
            ),
            Err(error) => Outcome::new(Status::Unsupported, error),
        },
        Kind::CpuConcurrency => match thread::available_parallelism() {
            Ok(count) => Outcome::new(
                Status::Pass,
                format!(
                    "{} logical CPU workers are available to this process",
                    count.get()
                ),
            ),
            Err(error) => Outcome::new(
                Status::Unsupported,
                format!("could not determine available CPU concurrency: {error}"),
            ),
        },
        Kind::RustToolchain => {
            let cargo = option_env!("CARGO").unwrap_or("cargo");
            let rustc = run_command("rustc", &["--version"], Duration::from_secs(5));
            let cargo_out = run_command(cargo, &["--version"], Duration::from_secs(5));
            match (rustc, cargo_out) {
                (Some(r), Some(c)) if r.code == Some(0) && c.code == Some(0) => Outcome::new(
                    Status::Pass,
                    format!("{}; {}", first_line(&r.stdout), first_line(&c.stdout)),
                ),
                _ => Outcome::new(Status::Fail, "rustc or cargo could not report its version"),
            }
        }
        Kind::PythonEnvironment => {
            let python = python_path(&options.sdk_root);
            if !python.is_file() {
                return Outcome::new(Status::Fail, format!("not found: {}", python.display()));
            }
            match run_command_path(&python, &["--version"], Duration::from_secs(5)) {
                Some(result) if result.code == Some(0) => Outcome::new(
                    Status::Pass,
                    format!("{} ({})", python.display(), first_line(&result.stdout)),
                ),
                Some(result) => Outcome::new(
                    Status::Fail,
                    format!(
                        "Python returned {:?}: {}",
                        result.code,
                        first_line(&result.stderr)
                    ),
                ),
                None => Outcome::new(Status::Fail, "could not start the venv Python executable"),
            }
        }
        Kind::SdkPackages => sdk_packages(&options.sdk_root),
        Kind::HipCompiler => {
            let hipcc = hipcc_path(&options.sdk_root);
            match run_command_path(&hipcc, &["--version"], Duration::from_secs(15)) {
                Some(result) if result.code == Some(0) => Outcome::new(
                    Status::Pass,
                    format!("{} — {}", hipcc.display(), first_line(&result.stdout)),
                ),
                Some(result) if result.timed_out => {
                    Outcome::new(Status::Fail, "hipcc --version exceeded the 15 second limit")
                }
                Some(result) => Outcome::new(
                    Status::Fail,
                    format!(
                        "hipcc returned {:?}: {}",
                        result.code,
                        first_line(&result.stderr)
                    ),
                ),
                None => Outcome::new(Status::Fail, format!("could not start {}", hipcc.display())),
            }
        }
        Kind::HipBackendBuild => match materialize_hip_backend() {
            Ok(_) => Outcome::new(
                Status::Pass,
                "gfx1103 HIP helper is embedded in this executable",
            ),
            Err(error) => Outcome::new(Status::Unsupported, error),
        },
        Kind::Hip(check) => {
            let outcome = run_hip_backend(check, &options.sdk_root, progress, options.mode);
            if check == "runtime"
                && outcome.status == Status::Pass
                && !outcome.detail.contains("ARCH=gfx1103")
            {
                Outcome::new(
                    Status::Fail,
                    format!(
                        "expected gfx1103 for Radeon 780M; HIP reported {}",
                        outcome.detail
                    ),
                )
            } else {
                outcome
            }
        }
        Kind::HipInfo => {
            let hip_info = options.sdk_root.join(r".venv\Scripts\hipInfo.exe");
            match run_command_path(&hip_info, &[], Duration::from_secs(20)) {
                Some(result) if result.code == Some(0) => {
                    let text = format!("{}\n{}", result.stdout, result.stderr);
                    let gpu = line_after(&text, "Name:")
                        .unwrap_or_else(|| "device enumerated".to_owned());
                    let arch = line_after(&text, "gcnArchName:")
                        .unwrap_or_else(|| "architecture not printed".to_owned());
                    Outcome::new(Status::Pass, format!("{gpu}; {arch}"))
                }
                Some(result) if result.timed_out => {
                    Outcome::new(Status::Fail, "hipInfo exceeded the 20 second limit")
                }
                Some(result) => Outcome::new(
                    Status::Fail,
                    format!(
                        "hipInfo exit {:?}: {}",
                        result.code,
                        first_line(&result.stderr)
                    ),
                ),
                None => Outcome::new(
                    Status::Unsupported,
                    format!("not found: {}", hip_info.display()),
                ),
            }
        }
        Kind::Library(dll) => load_rocm_dll(&options.sdk_root, dll),
        Kind::LibrarySymbol(dll, symbol) => load_rocm_symbol(&options.sdk_root, dll, symbol),
        Kind::AiFrameworks => {
            let python = python_path(&options.sdk_root);
            let script = "import importlib.metadata as m\nkeys=('torch','onnxruntime','llama-cpp-python','llama_cpp_python','vllm','transformers','triton')\nfound=[]\nfor d in m.distributions():\n n=(d.metadata.get('Name') or '').lower().replace('_','-')\n if any(k.replace('_','-') in n for k in keys): found.append(f'{n}=={d.version}')\nprint('\\n'.join(sorted(set(found))))";
            let result = run_command_path(&python, &["-c", script], Duration::from_secs(15));
            let Some(result) = result else {
                return Outcome::new(Status::Fail, "could not query Python package metadata");
            };
            if result.timed_out {
                return Outcome::new(Status::Fail, "Python package inventory exceeded 15 seconds");
            }
            if result.code != Some(0) {
                return Outcome::new(
                    Status::Fail,
                    format!("package inventory failed: {}", first_line(&result.stderr)),
                );
            }
            *ai_packages = result
                .stdout
                .lines()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect();
            if ai_packages.is_empty() {
                Outcome::new(Status::Na, "PyTorch, ONNX Runtime, llama-cpp-python, vLLM, and related packages are not installed in this venv")
            } else {
                Outcome::new(
                    Status::Pass,
                    format!(
                        "installed package inventory only (not proof of HIP inference): {}",
                        ai_packages.join(", ")
                    ),
                )
            }
        }
        Kind::LlamaBackend => {
            let Some(exe) = find_program(&["llama-cli.exe", "llama-cli", "llama.cpp.exe"]) else {
                *llama_has_hip = None;
                return Outcome::new(
                    Status::Na,
                    "llama.cpp CLI was not found on PATH; no download attempted",
                );
            };
            match run_command_path(&exe, &["--list-devices"], Duration::from_secs(15)) {
                Some(result) if result.timed_out => {
                    *llama_has_hip = Some(false);
                    Outcome::new(
                        Status::Unsupported,
                        "llama.cpp device listing exceeded the 15 second limit",
                    )
                }
                Some(result) => {
                    let combined = format!("{}\n{}", result.stdout, result.stderr);
                    let has_hip = combined.to_ascii_lowercase().contains("hip");
                    *llama_has_hip = Some(has_hip);
                    if has_hip && result.code == Some(0) {
                        Outcome::new(
                            Status::Pass,
                            format!(
                                "HIP backend appears in device listing: {}",
                                first_line(&result.stdout)
                            ),
                        )
                    } else {
                        Outcome::new(
                            Status::Unsupported,
                            format!(
                                "{} did not report a HIP device: {}",
                                exe.display(),
                                first_line(&combined)
                            ),
                        )
                    }
                }
                None => Outcome::new(Status::Fail, format!("could not start {}", exe.display())),
            }
        }
        Kind::ModelInference => run_model_inference(options, *llama_has_hip),
        Kind::WindowsAiLibraries => {
            let miopen = library_file(&options.sdk_root, "MIOpen.dll");
            let migraphx = library_file(&options.sdk_root, "MIGraphX.dll");
            if miopen.is_file() && migraphx.is_file() {
                Outcome::new(Status::Pass, "MIOpen.dll and MIGraphX.dll were found; their presence alone does not verify operators")
            } else {
                let candidates = [miopen, migraphx];
                let found = candidates
                    .iter()
                    .filter(|p| p.is_file())
                    .map(|p| {
                        p.file_name()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .into_owned()
                    })
                    .collect::<Vec<_>>();
                let detail = if found.is_empty() {
                    "MIOpen and MIGraphX are absent; AMD's Windows HIP SDK component list marks the AI libraries unavailable".to_owned()
                } else {
                    format!("only {} found; AMD's Windows HIP SDK component list marks the AI libraries unavailable", found.join(", "))
                };
                Outcome::new(Status::Unsupported, detail)
            }
        }
    }
}

fn sdk_packages(root: &Path) -> Outcome {
    let python = python_path(root);
    let script = "import importlib.metadata as m\nfor n in ('rocm','rocm-sdk-core','rocm-sdk-libraries','rocm-sdk-device-gfx1103'):\n try: print(f'{n}=={m.version(n)}')\n except m.PackageNotFoundError: print(f'{n}=MISSING')";
    let Some(result) = run_command_path(&python, &["-c", script], Duration::from_secs(10)) else {
        return Outcome::new(Status::Fail, "could not query ROCm package versions");
    };
    if result.timed_out {
        return Outcome::new(Status::Fail, "ROCm package query timed out");
    }
    let present = result
        .stdout
        .lines()
        .filter(|line| !line.ends_with("=MISSING"))
        .count();
    if result.code == Some(0) && present >= 3 {
        Outcome::new(Status::Pass, result.stdout.trim().replace('\n', "; "))
    } else {
        Outcome::new(
            Status::Fail,
            format!("{}", result.stdout.trim().replace('\n', "; ")),
        )
    }
}

fn run_hip_backend(check: &str, sdk_root: &Path, progress: Progress, mode: Mode) -> Outcome {
    let backend = match materialize_hip_backend() {
        Ok(path) => path,
        Err(error) => return Outcome::new(Status::Unsupported, error),
    };
    let mut command = Command::new(&backend);
    command
        .arg("--check")
        .arg(check)
        .env("ROCM_TEST_ROOT", sdk_root)
        .env(
            "CHECK_ROCM_PROFILE",
            match mode {
                Mode::Light => "light",
                Mode::Select | Mode::Normal => "normal",
                Mode::Heavy => "heavy",
            },
        );
    if let Ok(path) = env::var("PATH") {
        command.env("PATH", path);
    }
    command.stdout(Stdio::piped()).stderr(Stdio::inherit());
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            return Outcome::new(
                Status::Fail,
                format!("could not start HIP backend: {error}"),
            )
        }
    };
    let Some(stdout) = child.stdout.take() else {
        return Outcome::new(Status::Fail, "could not capture HIP backend output");
    };
    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || {
        for line in BufReader::new(stdout).lines().flatten() {
            if sender.send(line).is_err() {
                break;
            }
        }
    });
    let mut result = None;
    let timeout = if check.starts_with("bench-") {
        Duration::from_secs(90)
    } else {
        Duration::from_secs(30)
    };
    let started = Instant::now();
    let mut timed_out = false;
    loop {
        let line = match receiver.recv_timeout(Duration::from_millis(100)) {
            Ok(line) => line,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if started.elapsed() >= timeout {
                    timed_out = true;
                    let _ = child.kill();
                    break;
                }
                continue;
            }
        };
        if let Some(rest) = line.strip_prefix("PROGRESS\t") {
            let mut parts = rest.splitn(3, '\t');
            let percent = parts
                .next()
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(0.0)
                .clamp(0.0, 100.0);
            let message = parts.next().unwrap_or("GPU benchmark");
            show_progress(progress, percent, message);
        } else if let Some(rest) = line.strip_prefix("RESULT\t") {
            let mut parts = rest.splitn(2, '\t');
            let status = parse_status(parts.next().unwrap_or("FAIL"));
            let detail = parts
                .next()
                .unwrap_or("HIP backend returned no details")
                .to_owned();
            result = Some(Outcome::new(status, detail));
        } else if !line.trim().is_empty() {
            show_progress(progress, 0.0, &line);
        }
    }
    let exit = child.wait();
    if timed_out {
        return Outcome::new(
            Status::Fail,
            format!(
                "HIP backend exceeded the {} second limit and was stopped",
                timeout.as_secs()
            ),
        );
    }
    match (result, exit) {
        (Some(outcome), Ok(status)) if status.success() || outcome.status != Status::Fail => {
            outcome
        }
        (Some(outcome), Ok(_)) => outcome,
        (Some(outcome), Err(error)) => Outcome::new(
            Status::Fail,
            format!(
                "{}; waiting for HIP backend failed: {error}",
                outcome.detail
            ),
        ),
        (None, Ok(status)) => Outcome::new(
            Status::Fail,
            format!("HIP backend exited {status} without a RESULT line"),
        ),
        (None, Err(error)) => {
            Outcome::new(Status::Fail, format!("HIP backend wait failed: {error}"))
        }
    }
}

fn parse_status(text: &str) -> Status {
    match text {
        "PASS" => Status::Pass,
        "FAIL" => Status::Fail,
        "UNSUPPORTED" => Status::Unsupported,
        "N/A" => Status::Na,
        _ => Status::Fail,
    }
}

fn load_rocm_dll(root: &Path, dll: &str) -> Outcome {
    let path = library_file(root, dll);
    if !path.is_file() {
        return Outcome::new(
            Status::Unsupported,
            format!("not found: {}", path.display()),
        );
    }
    match load_dll(&path) {
        Ok(()) => Outcome::new(Status::Pass, format!("loaded {}", path.display())),
        Err(error) => Outcome::new(
            Status::Fail,
            format!("{} exists but could not load: {error}", path.display()),
        ),
    }
}

fn load_rocm_symbol(root: &Path, dll: &str, symbol: &str) -> Outcome {
    let path = library_file(root, dll);
    if !path.is_file() {
        return Outcome::new(
            Status::Unsupported,
            format!("not found: {}", path.display()),
        );
    }
    match load_dll_export(&path, symbol) {
        Ok(()) => Outcome::new(
            Status::Pass,
            format!("{} loaded and exported {symbol}", path.display()),
        ),
        Err(error) => Outcome::new(Status::Fail, format!("{}: {error}", path.display())),
    }
}

fn run_model_inference(options: &Options, llama_has_hip: Option<bool>) -> Outcome {
    let Some(model) = options.model.as_ref() else {
        return Outcome::new(
            Status::Na,
            "no --model path was supplied; inference is not attempted and no model is downloaded",
        );
    };
    if !model.is_file() {
        return Outcome::new(
            Status::Fail,
            format!("model file not found: {}", model.display()),
        );
    }
    let size = match fs::metadata(model) {
        Ok(metadata) => metadata.len(),
        Err(error) => {
            return Outcome::new(
                Status::Fail,
                format!("could not read model metadata: {error}"),
            )
        }
    };
    if size > 2 * 1024 * 1024 * 1024 {
        return Outcome::new(Status::Unrun, format!("model is {:.2} GiB; short smoke check is capped at 2 GiB to avoid large memory use", size as f64 / (1024f64.powi(3))));
    }
    let Some(exe) = find_program(&["llama-cli.exe", "llama-cli"]) else {
        return Outcome::new(
            Status::Unsupported,
            "--model was provided, but llama-cli is not on PATH",
        );
    };
    if llama_has_hip != Some(true) {
        return Outcome::new(
            Status::Unsupported,
            "llama.cpp did not report an available HIP device; inference was not started",
        );
    }
    let args = vec![
        "--model".to_owned(),
        model.to_string_lossy().into_owned(),
        "--prompt".to_owned(),
        "Return only the word OK.".to_owned(),
        "--n-predict".to_owned(),
        "8".to_owned(),
        "--n-gpu-layers".to_owned(),
        "99".to_owned(),
        "--no-display-prompt".to_owned(),
    ];
    let refs = args.iter().map(String::as_str).collect::<Vec<_>>();
    match run_command_path(&exe, &refs, Duration::from_secs(120)) {
        Some(result) if result.timed_out => Outcome::new(
            Status::Fail,
            "local llama.cpp smoke inference exceeded the 120 second limit and was stopped",
        ),
        Some(result) if result.code == Some(0) => Outcome::new(
            Status::Pass,
            format!(
                "8-token HIP offload smoke inference completed: {}",
                first_line(&result.stdout)
            ),
        ),
        Some(result) => Outcome::new(
            Status::Fail,
            format!(
                "llama.cpp exited {:?}: {}",
                result.code,
                first_line(&result.stderr)
            ),
        ),
        None => Outcome::new(Status::Fail, "could not start llama-cli"),
    }
}

fn python_path(root: &Path) -> PathBuf {
    root.join(r".venv\Scripts\python.exe")
}
fn hipcc_path(root: &Path) -> PathBuf {
    env::var_os("HIPCC")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join(r".venv\Scripts\hipcc.exe"))
}
fn library_dir(root: &Path) -> PathBuf {
    root.join(r".venv\Lib\site-packages\_rocm_sdk_libraries\bin")
}
fn library_file(root: &Path, dll: &str) -> PathBuf {
    library_dir(root).join(dll)
}

fn configure_sdk_path(root: &Path) {
    let mut paths = vec![
        root.join(r".venv\Scripts"),
        root.join(r".venv\Lib\site-packages\_rocm_sdk_libraries\bin"),
        root.join(r".venv\Lib\site-packages\_rocm_sdk_core\bin"),
        root.join(r".venv\Lib\site-packages\_rocm_sdk_core\lib\llvm\bin"),
    ];
    if let Some(old) = env::var_os("PATH") {
        paths.extend(env::split_paths(&old));
    }
    if let Ok(joined) = env::join_paths(paths) {
        env::set_var("PATH", joined);
    }
}

fn run_command(program: &str, args: &[&str], timeout: Duration) -> Option<CommandOutput> {
    let mut command = Command::new(program);
    command.args(args);
    run_command_builder(command, timeout)
}

fn run_command_path(program: &Path, args: &[&str], timeout: Duration) -> Option<CommandOutput> {
    let mut command = Command::new(program);
    command.args(args);
    run_command_builder(command, timeout)
}

fn run_command_builder(mut command: Command, timeout: Duration) -> Option<CommandOutput> {
    let mut child = command
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .ok()?;
    let start = Instant::now();
    let mut timed_out = false;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if start.elapsed() < timeout => thread::sleep(Duration::from_millis(50)),
            Ok(None) => {
                timed_out = true;
                let _ = child.kill();
                let _ = child.wait();
                break;
            }
            Err(_) => break,
        }
    }
    let mut stdout = String::new();
    let mut stderr = String::new();
    if let Some(mut pipe) = child.stdout.take() {
        let _ = pipe.read_to_string(&mut stdout);
    }
    if let Some(mut pipe) = child.stderr.take() {
        let _ = pipe.read_to_string(&mut stderr);
    }
    let code = child
        .try_wait()
        .ok()
        .flatten()
        .and_then(|status| status.code());
    Some(CommandOutput {
        code,
        stdout,
        stderr,
        timed_out,
    })
}

fn find_program(names: &[&str]) -> Option<PathBuf> {
    let path = env::var_os("PATH")?;
    for dir in env::split_paths(&path) {
        for name in names {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn first_line(text: &str) -> String {
    text.lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("(no output)")
        .chars()
        .take(240)
        .collect()
}

fn line_after(text: &str, key: &str) -> Option<String> {
    text.lines().find_map(|line| {
        line.trim()
            .strip_prefix(key)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    })
}

fn start_live_ui(
    started: Instant,
    total: usize,
    mode: Mode,
    sdk_root: &Path,
) -> Option<thread::JoinHandle<()>> {
    let interactive =
        std::io::stdin().is_terminal() && std::io::stdout().is_terminal() && enable_ansi_console();
    let mode_name = match mode {
        Mode::Select => "select",
        Mode::Light => "light",
        Mode::Normal => "normal",
        Mode::Heavy => "heavy",
    };
    let _ = RUN_LOG.set(Mutex::new(Vec::new()));
    log_event(format!(
        "check-rocm run started; mode={mode_name}; checks={total}"
    ));
    log_event(format!("SDK root: {}", sdk_root.display()));
    let _ = LIVE_UI.set(Mutex::new(LiveUi {
        interactive,
        started,
        total,
        mode: mode_name,
        sdk_root: sdk_root.display().to_string(),
        progress: None,
        inner_percent: 0.0,
        message: "準備中".to_owned(),
        finished: Vec::new(),
    }));
    if !interactive {
        println!("check-rocm | mode: {mode_name} | running {total} checks");
        return None;
    }
    print!("\x1b[2J\x1b[H");
    let _ = std::io::stdout().flush();
    LIVE_UI_STOP.store(false, Ordering::Relaxed);
    Some(thread::spawn(|| {
        let mut rendered_finished = 0usize;
        while !LIVE_UI_STOP.load(Ordering::Relaxed) {
            render_live_ui(&mut rendered_finished);
            thread::sleep(Duration::from_secs(1));
        }
    }))
}

fn stop_live_ui(handle: Option<thread::JoinHandle<()>>, interactive: bool) {
    LIVE_UI_STOP.store(true, Ordering::Relaxed);
    if let Some(handle) = handle {
        let _ = handle.join();
    }
    if interactive {
        print!("\x1b[2J\x1b[H");
        let _ = std::io::stdout().flush();
    }
}

fn render_live_ui(rendered_finished: &mut usize) {
    let Some(lock) = LIVE_UI.get() else { return };
    let ui = lock
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .clone();
    if !ui.interactive {
        return;
    }

    let elapsed = ui.started.elapsed().as_secs_f64();
    let eta = if let Some(progress) = ui.progress {
        let current_check_elapsed = progress.check_started.elapsed().as_secs_f64();
        (progress.seconds_per_check - current_check_elapsed).max(0.0)
            + progress.seconds_per_check * progress.total.saturating_sub(progress.index) as f64
    } else {
        ui.total as f64
    };
    let progress_percent = ui
        .progress
        .map(|progress| {
            (((progress.index - 1) as f64 + ui.inner_percent / 100.0)
                / progress.total.max(1) as f64
                * 100.0)
                .clamp(0.0, 99.9)
        })
        .unwrap_or(0.0);
    let bar_width = 40usize;
    let filled = ((progress_percent / 100.0) * bar_width as f64).floor() as usize;
    let (green, grey, reset, orange, white) = (
        "\x1b[38;5;46m",
        "\x1b[38;5;245m",
        "\x1b[0m",
        "\x1b[38;5;208m",
        "\x1b[97m",
    );
    let green_bar = "█".repeat(filled.min(bar_width));
    let grey_bar = "█".repeat(bar_width.saturating_sub(filled));
    let (current, category) = if let Some(progress) = ui.progress {
        (progress.title, short_category(progress.category))
    } else {
        ("初期化", "SYS")
    };
    let current_index = ui.progress.map(|p| p.index).unwrap_or(0);
    print!(
        "\x1b[1;1H{white}check-rocm{reset} | {} mode | {}\x1b[K",
        ui.mode, ui.sdk_root
    );
    print!(
        "\x1b[2;1H{orange}経過時間 {} / 予想残り時間 {}{reset}\x1b[K",
        clock_text(elapsed),
        clock_text(eta)
    );
    print!(
        "\x1b[3;1H{white}検証 {current_index:02}/{:02} | {category}: {current}{reset}\x1b[K",
        ui.total
    );
    print!(
        "\x1b[4;1H進行度 {:5.1}% [{green}{green_bar}{grey}{grey_bar}{reset}]\x1b[K",
        progress_percent
    );
    print!("\x1b[5;1H状態: {}\x1b[K", one_line(&ui.message));
    let visible = 14usize;
    let completed = ui.finished.len();
    print!(
        "\x1b[6;1H検査 {current_index:02}/{:02} | 完了 {completed:02} 件 | 完了結果の最新14件\x1b[K",
        ui.total
    );
    if completed != *rendered_finished {
        print!("\x1b[7;1H\x1b[J");
        let first_visible = completed.saturating_sub(visible);
        for (offset, row) in ui.finished.iter().skip(first_visible).enumerate() {
            print!(
                "\x1b[{};1H  {}[{}]{reset} {grey}{}: {}{reset}\x1b[K",
                7 + offset,
                status_color(row.status),
                status_label(row.status),
                short_category(&row.category),
                one_line(&row.title)
            );
        }
        *rendered_finished = completed;
    }
    let _ = std::io::stdout().flush();
}

fn show_progress(progress: Progress, inner_percent: f64, message: &str) {
    if message == "checking" {
        log_event(format!(
            "[RUNNING] {}: {}",
            progress.category, progress.title
        ));
    }
    if let Some(lock) = LIVE_UI.get() {
        let mut ui = lock.lock().unwrap_or_else(|error| error.into_inner());
        ui.progress = Some(progress);
        ui.inner_percent = inner_percent.clamp(0.0, 100.0);
        ui.message = if message == "checking" {
            "検査を開始".to_owned()
        } else {
            one_line(message)
        };
    }
    if message != "checking" {
        log_event(format!(
            "[PROGRESS] {}: {} — {}",
            short_category(progress.category),
            progress.title,
            one_line(message)
        ));
    } else if LIVE_UI.get().is_none_or(|lock| {
        !lock
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .interactive
    }) {
        println!(
            "[RUNNING] {}: {}",
            short_category(progress.category),
            progress.title
        );
    }
}

fn show_finished(progress: Progress, status: Status, detail: &str) {
    log_event(format!(
        "[{}] {}: {} — {}",
        status.text(),
        progress.category,
        progress.title,
        one_line(detail)
    ));
    if let Some(lock) = LIVE_UI.get() {
        let mut ui = lock.lock().unwrap_or_else(|error| error.into_inner());
        ui.finished.push(FinishedRow {
            category: progress.category.to_owned(),
            title: progress.title.to_owned(),
            status,
        });
    }
    if LIVE_UI.get().is_none_or(|lock| {
        !lock
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .interactive
    }) {
        println!(
            "[{}]  {}: {} — {}",
            status.text(),
            short_category(progress.category),
            progress.title,
            one_line(detail)
        );
    }
}

fn log_event(line: String) {
    if let Some(log) = RUN_LOG.get() {
        log.lock()
            .unwrap_or_else(|error| error.into_inner())
            .push(line);
    }
}

fn status_label(status: Status) -> &'static str {
    match status {
        Status::Pass => "pass",
        Status::Fail => "fail",
        Status::Unsupported => "unsupported",
        Status::Na => "n/a",
        Status::Unrun => "unrun",
    }
}

fn status_color(status: Status) -> &'static str {
    match status {
        Status::Pass => "\x1b[38;5;22m",
        Status::Fail => "\x1b[38;5;196m",
        Status::Unsupported => "\x1b[38;5;214m",
        Status::Na | Status::Unrun => "\x1b[38;5;245m",
    }
}

fn clock_text(seconds: f64) -> String {
    let total = seconds.ceil().max(0.0) as u64;
    format!("{:02}:{:02}", total / 60, total % 60)
}

fn short_category(category: &str) -> &'static str {
    match category {
        "Environment" => "ENV",
        "System Resources" => "SYS",
        "GPU / Runtime" => "GPU",
        "Compatibility" => "COMPAT",
        "Memory" => "RAM",
        "Compute / Precision" => "計算",
        "Parallel Features" => "並列",
        "Performance" => "性能",
        "ROCm Libraries" => "ライブラリ",
        "AI Inference" => "AI",
        _ => "その他",
    }
}

fn one_line(text: &str) -> String {
    text.replace(['\r', '\n'], " ")
}

struct Summary {
    score: Option<f64>,
    rating: &'static str,
    pass: usize,
    fail: usize,
    unsupported: usize,
    na: usize,
    unrun: usize,
    scored: usize,
    category_scores: BTreeMap<String, Option<f64>>,
}

fn summarize(checks: &[Check]) -> Summary {
    let pass = checks.iter().filter(|c| c.status == Status::Pass).count();
    let fail = checks.iter().filter(|c| c.status == Status::Fail).count();
    let unsupported = checks
        .iter()
        .filter(|c| c.status == Status::Unsupported)
        .count();
    let na = checks.iter().filter(|c| c.status == Status::Na).count();
    let unrun = checks.iter().filter(|c| c.status == Status::Unrun).count();
    let scored = pass + fail + unsupported;
    let mut category_scores = BTreeMap::new();
    let mut weighted = 0.0;
    let mut total_weight = 0.0;
    for (category, weight) in CATEGORY_WEIGHTS {
        let category_checks = checks
            .iter()
            .filter(|c| c.category == category && c.status.scored())
            .collect::<Vec<_>>();
        let score = if category_checks.is_empty() {
            None
        } else {
            let points = category_checks
                .iter()
                .filter(|c| c.status == Status::Pass)
                .count() as f64;
            let value = points * 100.0 / category_checks.len() as f64;
            weighted += value * weight;
            total_weight += weight;
            Some(value)
        };
        category_scores.insert(category.to_owned(), score);
    }
    let score = if total_weight == 0.0 {
        None
    } else {
        Some(weighted / total_weight)
    };
    let rating = rating_for(score);
    Summary {
        score,
        rating,
        pass,
        fail,
        unsupported,
        na,
        unrun,
        scored,
        category_scores,
    }
}

fn rating_for(score: Option<f64>) -> &'static str {
    match score {
        None => "N/A",
        Some(v) if v < 40.0 => "BAD",
        Some(v) if v < 60.0 => "FAIR",
        Some(v) if v < 75.0 => "GOOD",
        Some(v) if v < 95.0 => "EXCELLENT",
        Some(_) => "PERFECT",
    }
}

fn print_summary(summary: &Summary, checks: &[Check], duration: Duration, selected_count: usize) {
    let colored = std::io::stdout().is_terminal();
    let rating_color = if !colored {
        ""
    } else {
        match summary.rating {
            "BAD" => "\x1b[38;5;196m",
            "FAIR" => "\x1b[38;5;214m",
            "GOOD" => "\x1b[38;5;39m",
            "EXCELLENT" => "\x1b[38;5;46m",
            "PERFECT" => "\x1b[38;5;22m",
            _ => "\x1b[38;5;245m",
        }
    };
    let reset = if colored { "\x1b[0m" } else { "" };
    println!("=== 結果 ===");
    let completed_selected = summary.pass + summary.fail + summary.unsupported + summary.na;
    println!(
        "選択検査の完了: {completed_selected}/{selected_count} 件 | カタログ: {}/{} 件",
        checks.len(),
        checks.len()
    );
    match summary.score {
        Some(score) => println!(
            "評価: {rating_color}{}{reset}  |  {:.1}/100",
            summary.rating, score
        ),
        None => println!("評価: N/A  |  採点可能なチェックがありません"),
    }
    println!(
        "PASS {} | FAIL {} | UNSUPPORTED {} | N/A {} | UNRUN {} | 採点対象 {}",
        summary.pass, summary.fail, summary.unsupported, summary.na, summary.unrun, summary.scored
    );
    println!("経過時間: {:.1} 秒", duration.as_secs_f64());
    println!("カテゴリ別:");
    for (category, score) in &summary.category_scores {
        let value = score
            .map(|v| format!("{v:.1}%"))
            .unwrap_or_else(|| "採点対象なし".to_owned());
        println!("  {category:<22} {value}");
    }
    if checks.iter().any(|c| c.status == Status::Fail) {
        println!(
            "一つ以上のチェックが失敗しました。詳細はJSONとMarkdownレポートを確認してください。"
        );
    }
}

fn print_check_results(checks: &[Check]) {
    let colored = std::io::stdout().is_terminal();
    let grey = if colored { "\x1b[38;5;245m" } else { "" };
    let reset = if colored { "\x1b[0m" } else { "" };
    println!("\n=== 全検証結果 ===");
    for check in checks {
        let color = if colored {
            status_color(check.status)
        } else {
            ""
        };
        println!(
            "{color}[{}]{reset} {grey}{}: {} — {}{reset}",
            status_label(check.status),
            short_category(&check.category),
            check.title,
            one_line(&check.detail)
        );
    }
}

fn json_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 8);
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c < ' ' => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn render_json(generated: &str, summary: &Summary, checks: &[Check], duration: Duration) -> String {
    let score = summary
        .score
        .map(|v| format!("{v:.2}"))
        .unwrap_or_else(|| "null".to_owned());
    let mut out = String::new();
    out.push_str("{\n  \"schema\": \"check-rocm/v1\",\n");
    out.push_str(&format!(
        "  \"generated_utc\": \"{}\",\n",
        json_escape(generated)
    ));
    out.push_str(&format!(
        "  \"duration_seconds\": {:.3},\n",
        duration.as_secs_f64()
    ));
    out.push_str(&format!(
        "  \"score\": {},\n  \"rating\": \"{}\",\n",
        score, summary.rating
    ));
    out.push_str("  \"scoring\": {\"pass\": ");
    out.push_str(&summary.pass.to_string());
    out.push_str(&format!(", \"fail\": {}, \"unsupported\": {}, \"na\": {}, \"unrun\": {}, \"included_checks\": {}}},\n", summary.fail, summary.unsupported, summary.na, summary.unrun, summary.scored));
    out.push_str("  \"categories\": [\n");
    for (index, (category, value)) in summary.category_scores.iter().enumerate() {
        let score = value
            .map(|v| format!("{v:.2}"))
            .unwrap_or_else(|| "null".to_owned());
        out.push_str(&format!(
            "    {{\"name\": \"{}\", \"score\": {}}}{}\n",
            json_escape(category),
            score,
            if index + 1 == summary.category_scores.len() {
                ""
            } else {
                ","
            }
        ));
    }
    out.push_str("  ],\n  \"checks\": [\n");
    for (index, check) in checks.iter().enumerate() {
        out.push_str(&format!(
            "    {{\"category\": \"{}\", \"name\": \"{}\", \"status\": \"{}\", \"detail\": \"{}\", \"duration_ms\": {}}}{}\n",
            json_escape(&check.category), json_escape(&check.title), check.status.text(), json_escape(&check.detail), check.duration_ms,
            if index + 1 == checks.len() { "" } else { "," }
        ));
    }
    out.push_str("  ]\n}\n");
    out
}

fn render_markdown(
    generated: &str,
    summary: &Summary,
    checks: &[Check],
    duration: Duration,
) -> String {
    let mut out = format!("# ROCm / HIP 診断レポート\n\n- 実行日時 (UTC): `{generated}`\n- 所要時間: `{:.1} 秒`\n- 評価: **{}**\n- 総合スコア: **{}**\n- 採点対象: `{}` 件\n\n", duration.as_secs_f64(), summary.rating, summary.score.map(|v| format!("{v:.1}/100")).unwrap_or_else(|| "N/A".to_owned()), summary.scored);
    out.push_str("## 判定内訳\n\n| 状態 | 件数 | 採点 |\n|---|---:|---|\n");
    out.push_str(&format!("| PASS | {} | 加点 |\n| FAIL | {} | 0点 |\n| UNSUPPORTED | {} | 0点 |\n| N/A | {} | 除外 |\n| UNRUN | {} | 除外 |\n\n", summary.pass, summary.fail, summary.unsupported, summary.na, summary.unrun));
    out.push_str("カテゴリごとにPASS率を計算し、チェック対象があるカテゴリだけを重み付け平均します。カテゴリ重みは環境9%、システム資源5%、GPU/ランタイム18%、互換性8%、メモリ15%、計算/精度15%、並列10%、性能8%、ROCmライブラリ7%、AI推論5%です。評価境界はBAD <40、FAIR <60、GOOD <75、EXCELLENT <95、PERFECT >=95です。\n\n");
    out.push_str("## カテゴリスコア\n\n| 区分 | 重み | スコア |\n|---|---:|---:|\n");
    for (category, weight) in CATEGORY_WEIGHTS {
        let value = summary
            .category_scores
            .get(category)
            .and_then(|v| *v)
            .map(|v| format!("{v:.1}%"))
            .unwrap_or_else(|| "採点対象なし".to_owned());
        out.push_str(&format!("| {category} | {weight:.0}% | {value} |\n"));
    }
    out.push_str("\n## チェック詳細\n\n| 区分 | チェック | 状態 | 結果 | 時間 (ms) |\n|---|---|---|---|---:|\n");
    for check in checks {
        out.push_str(&format!(
            "| {} | {} | **{}** | {} | {} |\n",
            md_escape(&check.category),
            md_escape(&check.title),
            check.status.text(),
            md_escape(&check.detail),
            check.duration_ms
        ));
    }
    out.push_str("\n## HIPで確認できる範囲と限界\n\nHIP APIで確認できるのは、デバイス列挙、アーキテクチャ文字列、メモリ割当と転送、カーネル起動、演算結果、ストリーム/イベント、HIPライブラリのロードです。温度・消費電力、長時間の安定性、Windowsドライバーの完全な認証状態、実際のAIモデルの品質や大規模モデルの適合性はHIPだけでは証明できません。Radeon 780Mは共有メモリを使うAPUです。メモリ合計/空きはHIPが報告する時点の可視値であり、専用VRAM容量ではありません。\n\n");
    out.push_str("このツールは全VRAM書き込み、熱ストレス、電力上限探査、外部モデルのダウンロードを行いません。AIチェックは既に入っているライブラリ/llama.cppの検出だけを既定で行い、実推論は `--model` でローカルGGUFを明示した場合に限り、2 GiB以下・最大8トークン・120秒で実行します。\n");
    out
}

fn md_escape(text: &str) -> String {
    text.replace('|', "\\|")
        .replace('\n', " ")
        .replace('\r', " ")
}

fn timestamp_utc() -> String {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct SystemTime {
            year: u16,
            month: u16,
            day_of_week: u16,
            day: u16,
            hour: u16,
            minute: u16,
            second: u16,
            milliseconds: u16,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetSystemTime(value: *mut SystemTime);
        }
        let mut value = SystemTime {
            year: 0,
            month: 0,
            day_of_week: 0,
            day: 0,
            hour: 0,
            minute: 0,
            second: 0,
            milliseconds: 0,
        };
        unsafe {
            GetSystemTime(&mut value);
        }
        return format!(
            "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
            value.year, value.month, value.day, value.hour, value.minute, value.second
        );
    }
    #[cfg(not(windows))]
    {
        let epoch = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        format!("unix-{epoch}")
    }
}

#[cfg(windows)]
fn load_dll(path: &Path) -> Result<(), String> {
    load_dll_export(path, "")
}

#[cfg(windows)]
fn load_dll_export(path: &Path, symbol: &str) -> Result<(), String> {
    use std::os::windows::ffi::OsStrExt;
    use std::ptr;
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExW(
            file_name: *const u16,
            file: *mut std::ffi::c_void,
            flags: u32,
        ) -> *mut std::ffi::c_void;
        fn FreeLibrary(module: *mut std::ffi::c_void) -> i32;
        fn GetProcAddress(module: *mut std::ffi::c_void, name: *const i8) -> *mut std::ffi::c_void;
    }
    const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x00000008;
    let wide = path
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect::<Vec<_>>();
    let module = unsafe {
        LoadLibraryExW(
            wide.as_ptr(),
            ptr::null_mut(),
            LOAD_WITH_ALTERED_SEARCH_PATH,
        )
    };
    if module.is_null() {
        return Err(std::io::Error::last_os_error().to_string());
    }
    if !symbol.is_empty() {
        let name = std::ffi::CString::new(symbol).map_err(|error| error.to_string())?;
        let address = unsafe { GetProcAddress(module, name.as_ptr()) };
        if address.is_null() {
            let error = std::io::Error::last_os_error().to_string();
            unsafe {
                FreeLibrary(module);
            }
            return Err(format!("export {symbol} is unavailable ({error})"));
        }
    }
    unsafe {
        FreeLibrary(module);
    }
    Ok(())
}

#[cfg(not(windows))]
fn load_dll(_path: &Path) -> Result<(), String> {
    Err("Windows DLL loading is unavailable on this host".to_owned())
}

#[cfg(not(windows))]
fn load_dll_export(_path: &Path, _symbol: &str) -> Result<(), String> {
    Err("Windows DLL loading is unavailable on this host".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(status: Status) -> Check {
        Check {
            category: "Environment".to_owned(),
            title: "test".to_owned(),
            status,
            detail: String::new(),
            duration_ms: 0,
        }
    }

    #[test]
    fn five_rating_tiers_use_documented_boundaries() {
        assert_eq!(rating_for(Some(0.0)), "BAD");
        assert_eq!(rating_for(Some(39.99)), "BAD");
        assert_eq!(rating_for(Some(40.0)), "FAIR");
        assert_eq!(rating_for(Some(60.0)), "GOOD");
        assert_eq!(rating_for(Some(75.0)), "EXCELLENT");
        assert_eq!(rating_for(Some(90.0)), "EXCELLENT");
        assert_eq!(rating_for(Some(94.99)), "EXCELLENT");
        assert_eq!(rating_for(Some(95.0)), "PERFECT");
        assert_eq!(rating_for(None), "N/A");
    }

    #[test]
    fn unsupported_is_zero_but_na_and_unrun_are_excluded() {
        let summary = summarize(&[
            check(Status::Pass),
            check(Status::Unsupported),
            check(Status::Na),
            check(Status::Unrun),
        ]);
        assert_eq!(summary.score, Some(50.0));
        assert_eq!(summary.scored, 2);
        assert_eq!(summary.na, 1);
        assert_eq!(summary.unrun, 1);
        assert_eq!(summary.rating, "FAIR");
    }

    #[test]
    fn json_escapes_strings_without_losing_unicode() {
        assert_eq!(
            json_escape("quote: \" slash: \\\n漢字"),
            "quote: \\\" slash: \\\\\\n漢字"
        );
    }

    #[test]
    fn profiles_have_thirty_five_sixty_five_and_one_hundred_two_checks() {
        let tasks = make_tasks();
        assert_eq!(tasks.len(), 102);
        let light_count = tasks.iter().filter(|task| is_light_task(task)).count();
        let heavy_only_count = tasks.iter().filter(|task| is_heavy_only(task)).count();
        let normal_count = tasks.len() - heavy_only_count;
        assert_eq!(light_count, 35);
        assert_eq!(normal_count, 65);
        assert_eq!(heavy_only_count, 37);
        assert!(light_count < tasks.len());
        assert!(tasks
            .iter()
            .any(|task| task.title == "FP32 block reduction"));
        assert!(tasks
            .iter()
            .any(|task| task.title == "Cross-stream event dependency"));
    }

    #[test]
    fn category_weights_sum_to_one_hundred() {
        let total: f64 = CATEGORY_WEIGHTS.iter().map(|(_, weight)| weight).sum();
        assert!((total - 100.0).abs() < f64::EPSILON);
    }

    #[test]
    fn every_declared_hip_check_has_a_backend_route() {
        let backend = include_str!("../hip/backend.cpp");
        for task in make_tasks() {
            if let Kind::Hip(check) = task.kind {
                assert!(
                    backend.contains(&format!("check == \"{check}\"")),
                    "missing HIP backend route for {check}"
                );
            }
        }
    }
}
