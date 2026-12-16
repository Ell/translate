// Windows only: ort links ONNX Runtime statically, and that always imports
// DirectML.dll. Delay-loading it lets the exe start where the DLL is
// missing (Wine, older Windows); it is only loaded if DirectML is used.
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    // The flags are MSVC linker syntax.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows")
        && std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc")
    {
        println!("cargo:rustc-link-arg=/DELAYLOAD:DirectML.dll");
        println!("cargo:rustc-link-lib=dylib=delayimp");
    }
}
