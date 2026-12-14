package com.knx.wakeupdemo;

import java.io.*;
import java.nio.*;

final class WakeClip {
    static final int RATE=48000;
    private final short[] history=new short[RATE*8/10];
    private final short[] clip=new short[history.length+5*RATE];
    private int cursor, available, used, remaining, skip;

    void remember(short[] pcm,int count){
        for(int i=0;i<count;i++){
            history[cursor]=pcm[i];
            cursor=(cursor+1)%history.length;
        }
        available=Math.min(history.length,available+count);
    }

    void start(int lookback){
        used=Math.min(available,Math.max(0,lookback));
        int first=(cursor-used+history.length)%history.length;
        for(int i=0;i<used;i++)clip[i]=history[(first+i)%history.length];
        skip=Math.max(0,-lookback);
        available=0;
        remaining=5*RATE;
    }

    boolean active(){return remaining>0;}

    boolean append(short[] pcm,int count){
        int offset=Math.min(skip,count);
        skip-=offset;
        int take=Math.min(count-offset,remaining);
        System.arraycopy(pcm,offset,clip,used,take);
        used+=take;
        remaining-=take;
        return remaining==0;
    }

    File save(File directory) throws IOException {
        if(!directory.isDirectory() && !directory.mkdirs())throw new IOException("无法创建录音目录");
        File file=new File(directory,"wake-"+System.currentTimeMillis()+".wav");
        File temporary=new File(directory,file.getName()+".part");
        ByteBuffer wav=ByteBuffer.allocate(44+used*2).order(ByteOrder.LITTLE_ENDIAN);
        wav.putInt(0x46464952).putInt(36+used*2).putInt(0x45564157);
        wav.putInt(0x20746d66).putInt(16).putShort((short)1).putShort((short)1);
        wav.putInt(RATE).putInt(RATE*2).putShort((short)2).putShort((short)16);
        wav.putInt(0x61746164).putInt(used*2);
        wav.asShortBuffer().put(clip,0,used);
        try(FileOutputStream out=new FileOutputStream(temporary)){out.write(wav.array());}
        if(!temporary.renameTo(file))throw new IOException("无法保存录音");
        return file;
    }
}
