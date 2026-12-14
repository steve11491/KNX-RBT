package com.knx.wakeupdemo;

final class NativeCommands {
    static { System.loadLibrary("knx-kws"); }
    static native long create(String directory);
    static native float[] resample(long handle, short[] pcm, int count);
    static native float[] classify(long handle, float[] pcm16k);
    static native void destroy(long handle);
    private NativeCommands() {}
}
