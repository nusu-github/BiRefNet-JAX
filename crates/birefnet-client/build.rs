//! Embed the cached `libLiteRt.so` directory into the binary RPATH so `birefnet-client`
//! launches without requiring `LD_LIBRARY_PATH` / `DYLD_LIBRARY_PATH`.

fn main() {
    println!("cargo:rerun-if-env-changed=DEP_LITERT_LIB_DIR");
    if let Ok(dir) = std::env::var("DEP_LITERT_LIB_DIR") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
    }
}
