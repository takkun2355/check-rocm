use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_hipcc(root: &Path) -> Option<PathBuf> {
    if let Some(path) = env::var_os("HIPCC").map(PathBuf::from) {
        if path.is_file() {
            return Some(path);
        }
    }
    let candidate = root.join(".venv").join("Scripts").join("hipcc.exe");
    if candidate.is_file() {
        return Some(candidate);
    }
    env::var_os("PATH").and_then(|path| {
        env::split_paths(&path)
            .map(|dir| dir.join("hipcc.exe"))
            .find(|path| path.is_file())
    })
}

fn main() {
    println!("cargo:rerun-if-changed=hip/backend.cpp");
    println!("cargo:rerun-if-env-changed=HIPCC");
    println!("cargo:rerun-if-env-changed=ROCM_TEST_ROOT");

    let root = env::var_os("ROCM_TEST_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"C:\ROCm-Test"));
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR is set by Cargo"));
    let embedded_backend = out_dir.join("check-rocm-hip.bin");
    fs::write(&embedded_backend, []).expect("create empty embedded HIP backend placeholder");
    let Some(hipcc) = find_hipcc(&root) else {
        println!("cargo:warning=hipcc was not found; HIP checks will report UNSUPPORTED.");
        return;
    };

    let backend = out_dir.join("check-rocm-hip.exe");
    let status = Command::new(&hipcc)
        .arg("-std=c++17")
        .arg("-O2")
        .arg("--offload-arch=gfx1103")
        .arg("hip/backend.cpp")
        .arg("-o")
        .arg(&backend)
        .status();

    match status {
        Ok(status) if status.success() && backend.is_file() => {
            fs::copy(&backend, &embedded_backend).expect("embed the compiled HIP backend");
            let _ = fs::remove_file(&backend);
            println!("cargo:warning=HIP backend built with {}", hipcc.display());
        }
        Ok(status) => {
            println!(
                "cargo:warning=hipcc exited with {status}; HIP checks will report UNSUPPORTED."
            );
            println!("cargo:rustc-env=CHECK_ROCM_HIP_BACKEND=");
        }
        Err(error) => {
            println!(
                "cargo:warning=Could not start hipcc: {error}; HIP checks will report UNSUPPORTED."
            );
            println!("cargo:rustc-env=CHECK_ROCM_HIP_BACKEND=");
        }
    }
}
