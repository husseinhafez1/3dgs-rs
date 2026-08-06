use spirv_builder::SpirvBuilder;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Re-run this script if the shader source changes.
    println!("cargo:rerun-if-changed=shaders/src");
    println!("cargo:rerun-if-changed=shaders/Cargo.toml");

    let result = SpirvBuilder::new("shaders", "spirv-unknown-vulkan1.2")
        .build()?;
    println!("cargo:rustc-env=SHADER_SPV_PATH={}", result.module.unwrap_single().display());
    Ok(())
}