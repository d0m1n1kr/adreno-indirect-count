//! The repro as a NativeActivity, so that it can run in a debuggable APK with
//! the Khronos validation layer packed in. No Java code and no glue crate: the
//! activity starts a thread that runs the variants, writes the results to
//! logcat and finishes the activity.

use std::ffi::{CString, c_char, c_int, c_void};

#[link(name = "log")]
unsafe extern "C" {
    fn __android_log_write(priority: c_int, tag: *const c_char, text: *const c_char) -> c_int;
}

#[link(name = "android")]
unsafe extern "C" {
    fn ANativeActivity_finish(activity: *mut c_void);
}

const ANDROID_LOG_INFO: c_int = 4;

pub fn log(line: &str) {
    let text = CString::new(line.replace('\0', " ")).unwrap_or_default();
    unsafe {
        __android_log_write(
            ANDROID_LOG_INFO,
            c"adreno-indirect-count".as_ptr(),
            text.as_ptr(),
        );
    }
}

/// Called by Android's NativeActivity when the activity is created.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ANativeActivity_onCreate(
    activity: *mut c_void,
    _saved_state: *mut c_void,
    _saved_state_size: usize,
) {
    let activity = activity as usize;
    std::thread::spawn(move || {
        crate::run_all();
        // May be called from any thread.
        unsafe { ANativeActivity_finish(activity as *mut c_void) };
    });
}
