package com.knx.wakeupdemo;

final class NativeKws {
    static { System.loadLibrary("knx-kws"); }
    static native long create(String modelDirectory);
    static native String accept(long handle, short[] samples, int count);
    static native void destroy(long handle);
    static native void reset(long handle);
    private NativeKws() {}
}
