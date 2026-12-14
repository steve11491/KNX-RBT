package com.knx.wakeupdemo;

import java.util.Arrays;

/** Energy endpointing only. The trained seven-class model decides command/unknown. */
final class CommandCapture {
    private final float[] frame=new float[320],pre=new float[3840],speech=new float[128000];
    private final double onset,offset;
    private int fill,preAt,preCount,used,total,voiced,silent,skip=2560;
    boolean started,finished,timedOut;
    CommandCapture(double floor){onset=Math.max(0.00035, floor*1.78);offset=Math.max(0.00025,floor*1.41);}
    void feed(float[] pcm){
        for(float v:pcm){
            if(finished)break;
            if(skip>0){skip--;continue;}
            frame[fill++]=v;
            if(fill==320){fill=0;consume();}
        }
    }
    private void consume(){
        total+=320;double energy=0;for(float v:frame)energy+=v*v;double rms=Math.sqrt(energy/320);
        if(!started){
            for(float v:frame){pre[preAt]=v;preAt=(preAt+1)%pre.length;preCount=Math.min(preCount+1,pre.length);}
            voiced=rms>=onset?voiced+320:0;
            if(voiced>=960){
                started=true;int first=(preAt-preCount+pre.length)%pre.length;
                for(int i=0;i<preCount;i++)speech[used++]=pre[(first+i)%pre.length];
            }else if(total>=128000){timedOut=true;finished=true;}
            return;
        }
        System.arraycopy(frame,0,speech,used,320);used+=320;
        silent=rms<offset?silent+320:0;
        if(silent>=10240 || used>=102400)finished=true;
    }
    float[] audio(){if(!finished||timedOut)throw new IllegalStateException("Command is not ready");return Arrays.copyOf(speech,used);}
}
