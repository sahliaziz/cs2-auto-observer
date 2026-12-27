@echo off
setlocal
cd /d "%~dp0"

set "TC=%USERPROFILE%\.rustup\toolchains\stable-x86_64-pc-windows-gnu\lib\rustlib\x86_64-pc-windows-gnu"
set "BIN=%TC%\bin"
set "GNULIB=%TC%\lib\self-contained"
set "PATH=%USERPROFILE%\.cargo\bin;%BIN%;%PATH%"
set "CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_LINKER=%BIN%\rust-lld.exe"
set "RUSTFLAGS=-C linker-flavor=ld.lld -C link-self-contained=yes -C link-arg=-L%GNULIB%"

echo Building auto-observer-rs.exe (release)...
cargo build --target x86_64-pc-windows-gnullvm --release
if %ERRORLEVEL% NEQ 0 (
    echo Build failed!
    pause
    exit /b %ERRORLEVEL%
)

copy /Y "target\x86_64-pc-windows-gnullvm\release\auto-observer-rs.exe" "..\auto-observer-rs.exe" >nul
echo.
echo Built standalone executable: ..\auto-observer-rs.exe
