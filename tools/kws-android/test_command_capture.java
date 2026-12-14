package com.knx.wakeupdemo;

import java.util.Arrays;

/** Host JVM regression for endpointing, timeout, weak/far speech and steady noise. */
final class CaptureRegression {
    static void feed(CommandCapture capture,double level,int frames){
        float[] frame=new float[320];for(int i=0;i<320;i++)frame[i]=(float)(level*Math.sin(i*0.13)*1.41421356);
        for(int i=0;i<frames;i++)capture.feed(frame);
    }
    static void check(boolean condition,String message){if(!condition)throw new AssertionError(message);}
    public static void main(String[] args){
        CommandCapture quiet=new CommandCapture(.0001);feed(quiet,0,30);feed(quiet,.001,50);feed(quiet,0,40);
        check(quiet.started && quiet.finished && !quiet.timedOut,"Weak speech was lost");
        check(quiet.audio().length>=16000,"Speech truncated");
        CommandCapture noise=new CommandCapture(.02);feed(noise,.02,500);
        check(noise.finished && noise.timedOut && !noise.started,"Steady noise should time out");
        CommandCapture mixed=new CommandCapture(.02);feed(mixed,.02,25);feed(mixed,.045,65);feed(mixed,.02,40);
        check(mixed.finished && mixed.started && !mixed.timedOut,"Speech above background lost");
        CommandCapture maximum=new CommandCapture(.001);feed(maximum,0,10);feed(maximum,.1,500);
        check(maximum.finished && maximum.audio().length<=128000,"Utterance cap failed");
        CommandCapture click=new CommandCapture(.001);feed(click,0,20);feed(click,.2,1);feed(click,0,450);
        check(click.timedOut,"A single impulse should not start a command");
        System.out.println("CommandCapture: weak speech, noise timeout, speech+noise, cap, impulse passed");
    }
}
