package com.knx.wakeupdemo;

import android.Manifest;
import android.app.Activity;
import android.content.*;
import android.content.pm.PackageManager;
import android.graphics.*;
import android.graphics.drawable.GradientDrawable;
import android.os.*;
import android.text.TextUtils;
import android.view.*;
import android.widget.*;
import java.text.SimpleDateFormat;
import java.util.*;

public final class MainActivity extends Activity {
    private static final int BG=Color.rgb(11,18,32), PANEL=Color.rgb(20,32,51), EDGE=Color.rgb(36,55,77);
    private static final int WHITE=Color.rgb(238,245,252), MUTED=Color.rgb(143,163,186), TEAL=Color.rgb(56,222,195), AMBER=Color.rgb(255,190,104);
    private final Handler handler=new Handler(Looper.getMainLooper());
    private final SimpleDateFormat clockFormat=new SimpleDateFormat("HH:mm:ss",Locale.CHINA);
    private WakeService service;private boolean bound;
    private TextView clock,badge,title,description,device,level,session,xiao,kang,last;
    private Button start,stop,clear;private LinearLayout history,leftPanel;private Meter meter;private int renderedRevision=-1,lastBorder=0;
    private Button direct;
    private android.media.MediaPlayer playback;
    private void play(String name){
        java.io.File file=new java.io.File(new java.io.File(getFilesDir(),"recordings"),name);
        if(playback!=null){playback.release();playback=null;}
        try{
            playback=new android.media.MediaPlayer();
            playback.setDataSource(file.getAbsolutePath());
            playback.setOnPreparedListener(android.media.MediaPlayer::start);
            playback.setOnErrorListener((player,what,extra)->{
                Toast.makeText(this,"无法播放录音",Toast.LENGTH_SHORT).show();
                return true;
            });
            playback.prepareAsync();
        }catch(java.io.IOException e){
            playback.release();playback=null;
            Toast.makeText(this,"无法打开录音",Toast.LENGTH_SHORT).show();
        }
    }
    @Override protected void onDestroy(){if(playback!=null)playback.release();super.onDestroy();}
    private final ServiceConnection connection=new ServiceConnection(){
        @Override public void onServiceConnected(ComponentName name,IBinder binder){service=((WakeService.LocalBinder)binder).service();renderedRevision=-1;}
        @Override public void onServiceDisconnected(ComponentName name){service=null;}
    };

    @Override public void onCreate(Bundle saved){
        super.onCreate(saved);getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON|WindowManager.LayoutParams.FLAG_FULLSCREEN);
        getWindow().setNavigationBarColor(BG);buildUi();
    }
    @Override protected void onStart(){super.onStart();bound=bindService(new Intent(this,WakeService.class),connection,BIND_AUTO_CREATE);handler.post(refresh);}
    @Override protected void onStop(){handler.removeCallbacks(refresh);if(bound){unbindService(connection);bound=false;}service=null;super.onStop();}
    private final Runnable refresh=new Runnable(){@Override public void run(){content(clock,clockFormat.format(new Date()));if(service!=null)render(service.snapshot());handler.postDelayed(this,120);}};
    private void content(TextView view,String value){if(!TextUtils.equals(view.getText(),value))view.setText(value);}
    private int dp(float value){return Math.round(value*getResources().getDisplayMetrics().density);}
    private GradientDrawable background(int color,int stroke,float radius){GradientDrawable d=new GradientDrawable();d.setColor(color);d.setCornerRadius(dp(radius));if(stroke!=0)d.setStroke(dp(1),stroke);return d;}
    private TextView text(String value,int size,int color){TextView t=new TextView(this);t.setText(value);t.setTextSize(size);t.setTextColor(color);t.setFontFeatureSettings("tnum");return t;}
    private LinearLayout column(){LinearLayout l=new LinearLayout(this);l.setOrientation(LinearLayout.VERTICAL);return l;}
    private LinearLayout row(){LinearLayout l=new LinearLayout(this);l.setOrientation(LinearLayout.HORIZONTAL);l.setGravity(Gravity.CENTER_VERTICAL);return l;}
    private void gap(LinearLayout parent,int height){View v=new View(this);parent.addView(v,new LinearLayout.LayoutParams(1,dp(height)));}
    private void pad(View v,int amount){v.setPadding(dp(amount),dp(amount),dp(amount),dp(amount));}
    private Button button(String value,int fill,int foreground){Button b=new Button(this);b.setText(value);b.setAllCaps(false);b.setTextSize(17);b.setTextColor(foreground);b.setTypeface(null,1);b.setBackground(background(fill,fill==PANEL?EDGE:0,12));b.setMinHeight(0);b.setMinimumHeight(0);b.setPadding(dp(12),0,dp(12),0);return b;}

    private void buildUi(){
        LinearLayout root=column();root.setBackgroundColor(BG);root.setPadding(dp(30),dp(24),dp(30),dp(16));setContentView(root);
        LinearLayout header=row();LinearLayout heading=column();
        TextView brand=text("KNX  /  VOICE LAB",11,TEAL);brand.setLetterSpacing(0.16f);heading.addView(brand);
        TextView h=text("唤醒后录音检查",30,WHITE);h.setTypeface(null,1);heading.addView(h);
        gap(heading,3);heading.addView(text("RK3588  ·  USB 麦克风实时检测",13,MUTED));
        header.addView(heading,new LinearLayout.LayoutParams(0,-2,1));
        LinearLayout right=column();right.setGravity(Gravity.RIGHT);clock=text("--:--:--",20,WHITE);clock.setGravity(Gravity.RIGHT);right.addView(clock);
        gap(right,8);badge=text("正在连接设备",12,MUTED);badge.setGravity(Gravity.CENTER);badge.setPadding(dp(14),dp(7),dp(14),dp(7));badge.setBackground(background(PANEL,EDGE,20));right.addView(badge,new LinearLayout.LayoutParams(-2,-2));
        header.addView(right,new LinearLayout.LayoutParams(dp(230),-2));root.addView(header);gap(root,22);

        LinearLayout content=row();content.setGravity(Gravity.TOP);root.addView(content,new LinearLayout.LayoutParams(-1,0,1));
        leftPanel=column();pad(leftPanel,25);leftPanel.setBackground(background(PANEL,EDGE,20));
        LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(0,-1,0.94f);lp.setMargins(0,0,dp(18),0);content.addView(leftPanel,lp);
        TextView listenLabel=text("实时监听",13,MUTED);leftPanel.addView(listenLabel);gap(leftPanel,10);
        title=text("准备开始",32,WHITE);title.setTypeface(null,1);leftPanel.addView(title);
        gap(leftPanel,8);description=text("点击开始，测试 USB 麦克风唤醒",15,MUTED);description.setMinLines(2);leftPanel.addView(description,new LinearLayout.LayoutParams(-1,dp(48)));
        meter=new Meter();leftPanel.addView(meter,new LinearLayout.LayoutParams(-1,0,1));
        LinearLayout info=row();level=text("输入音量  —",12,MUTED);session=text("00:00",12,MUTED);info.addView(level,new LinearLayout.LayoutParams(0,-2,1));info.addView(session);leftPanel.addView(info);gap(leftPanel,15);
        device=text("等待设备信息",12,MUTED);device.setSingleLine();device.setEllipsize(TextUtils.TruncateAt.END);leftPanel.addView(device);gap(leftPanel,13);
        LinearLayout phrases=row();for(String word:new String[]{"小诺小诺","康伴康伴"}){TextView chip=text(word,18,WHITE);chip.setGravity(Gravity.CENTER);chip.setPadding(dp(12),dp(10),dp(12),dp(10));chip.setBackground(background(Color.rgb(28,45,65),0,10));LinearLayout.LayoutParams p=new LinearLayout.LayoutParams(0,-2,1);p.setMargins(0,0,word.startsWith("小")?dp(10):0,0);phrases.addView(chip,p);}leftPanel.addView(phrases);gap(leftPanel,18);
        LinearLayout controls=row();start=button("开始监听",TEAL,BG);stop=button("停止监听",PANEL,WHITE);
        LinearLayout.LayoutParams first=new LinearLayout.LayoutParams(0,dp(54),1);first.setMargins(0,0,dp(12),0);controls.addView(start,first);controls.addView(stop,new LinearLayout.LayoutParams(0,dp(54),1));leftPanel.addView(controls);
        start.setOnClickListener(v->startListening());stop.setOnClickListener(v->{if(service!=null)service.requestStop();});
        gap(leftPanel,10);direct=button("直接录音（跳过唤醒）",Color.rgb(28,45,65),WHITE);direct.setTextSize(14);
        leftPanel.addView(direct,new LinearLayout.LayoutParams(-1,dp(42)));direct.setOnClickListener(v->{if(service!=null)service.armCommand();});

        LinearLayout side=column();content.addView(side,new LinearLayout.LayoutParams(0,-1,1.06f));
        side.addView(text("唤醒后录音",25,TEAL));
        side.addView(text("从唤醒词结束处开始保存。点击 WAV 记录回听。",14,MUTED));
        gap(side,10);
        LinearLayout totals=row();xiao=text("小诺 0",12,MUTED);kang=text("康伴 0",12,MUTED);
        totals.addView(xiao,new LinearLayout.LayoutParams(0,-2,1));
        totals.addView(kang,new LinearLayout.LayoutParams(0,-2,1));side.addView(totals);gap(side,10);
        LinearLayout log=column();pad(log,16);log.setBackground(background(PANEL,EDGE,20));side.addView(log,new LinearLayout.LayoutParams(-1,0,1));
        LinearLayout logHeader=row();TextView logTitle=text("测试记录",19,WHITE);logTitle.setTypeface(null,1);logHeader.addView(logTitle,new LinearLayout.LayoutParams(0,-2,1));
        clear=button("清空",Color.rgb(28,45,65),MUTED);clear.setTextSize(13);logHeader.addView(clear,new LinearLayout.LayoutParams(dp(64),dp(36)));log.addView(logHeader);
        clear.setOnClickListener(v->{if(service!=null)service.clearHistory();});gap(log,10);
        last=text("尚未触发",13,MUTED);log.addView(last);gap(log,10);
        ScrollView scroll=new ScrollView(this);scroll.setFillViewport(true);scroll.setVerticalScrollBarEnabled(false);history=column();scroll.addView(history);log.addView(scroll,new LinearLayout.LayoutParams(-1,0,1));
        gap(root,15);LinearLayout footer=row();footer.addView(text("WAV 保存在设备本地",11,MUTED),new LinearLayout.LayoutParams(0,-2,1));footer.addView(text("48 kHz / 单声道",11,MUTED));root.addView(footer);
        start.setEnabled(false);stop.setEnabled(false);
    }
    private LinearLayout countCard(String word,int color){LinearLayout card=column();card.setPadding(dp(22),dp(17),dp(22),dp(14));card.setBackground(background(PANEL,EDGE,18));card.addView(text(word,18,WHITE));TextView count=text("0",42,color);count.setTypeface(null,1);card.addView(count);card.addView(text("累计触发",11,MUTED));return card;}
    private void startListening(){
        if(checkSelfPermission(Manifest.permission.RECORD_AUDIO)!=PackageManager.PERMISSION_GRANTED){requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO},7);return;}
        startForegroundService(new Intent(this,WakeService.class).setAction(WakeService.START));
    }
    @Override public void onRequestPermissionsResult(int code,String[] permissions,int[] results){super.onRequestPermissionsResult(code,permissions,results);if(code==7 && results.length>0 && results[0]==PackageManager.PERMISSION_GRANTED)startListening();else Toast.makeText(this,"允许麦克风权限后才能开始监听",Toast.LENGTH_LONG).show();}
    private void render(WakeService.Snapshot s){
        boolean pulse=s.recording && System.currentTimeMillis()-s.lastWake<1800;
        String heading="command_wait".equals(s.phase)?"请说测量指令":"command_speech".equals(s.phase)?"正在录音":"command_processing".equals(s.phase)?"正在识别":pulse?"唤醒成功":s.recording?"等待唤醒":"initializing".equals(s.phase)?"正在准备":"stopping".equals(s.phase)?"正在停止":"error".equals(s.phase)?"需要检查":"准备开始";
        content(title,heading);title.setTextColor(pulse?AMBER:WHITE);content(description,s.detail);
        int border=pulse?AMBER:s.recording?Color.rgb(36,107,108):EDGE;if(lastBorder!=border){leftPanel.setBackground(background(PANEL,border,20));lastBorder=border;}
        content(badge,s.recording?"●  正在监听":s.usbPresent?"USB 已连接":"未连接 USB 麦克风");badge.setTextColor(s.recording?TEAL:s.usbPresent?WHITE:AMBER);
        content(device,"麦克风  "+(s.routeConfirmed?s.routedName:s.usbPresent?s.inputName:"请连接 USB 麦克风"));
        content(level,s.recording?String.format(Locale.CHINA,"输入音量  %.0f dBFS",s.rmsDb):"输入音量  —");
        content(session,String.format(Locale.CHINA,"%02d:%02d",(int)s.elapsed/60,(int)s.elapsed%60));
        start.setEnabled(!s.working && s.usbPresent);start.setAlpha(start.isEnabled()?1f:0.4f);
        stop.setEnabled(s.working && !"stopping".equals(s.phase));stop.setAlpha(stop.isEnabled()?1f:0.4f);
        direct.setEnabled("listening".equals(s.phase));direct.setAlpha(direct.isEnabled()?1f:0.4f);
        meter.feed(s.recording?(float)Math.min(1,Math.pow(10,(s.rmsDb+15)/20)):0,s.recording);
        content(xiao,"小诺唤醒 "+s.xiao);content(kang,"康伴唤醒 "+s.kang);clear.setEnabled(!s.events.isEmpty());
        content(last,s.lastWake==0?"尚未触发":"最近一次  "+s.lastKeyword+"  ·  "+clockFormat.format(new Date(s.lastWake)));
        if(renderedRevision!=s.revision){
            renderedRevision=s.revision;history.removeAllViews();
            if(s.events.isEmpty()){TextView empty=text("唤醒后直接说指令。\n录音保存后，点击记录回听。",14,MUTED);empty.setGravity(Gravity.CENTER);history.addView(empty,new LinearLayout.LayoutParams(-1,-1));}
            for(WakeService.Event event:s.events){
                if(!"recording".equals(event.kind) && !"wake".equals(event.kind))continue;
                LinearLayout lineRow=row();lineRow.setPadding(0,dp(9),0,dp(9));LinearLayout label=column();
                TextView word=text(event.word,17,"command".equals(event.kind)?TEAL:AMBER);word.setTypeface(null,1);label.addView(word);
                if("recording".equals(event.kind)){word.setTextColor(TEAL);lineRow.setOnClickListener(v->play(event.word));}
                lineRow.addView(label,new LinearLayout.LayoutParams(0,-2,1));lineRow.addView(text(clockFormat.format(new Date(event.time)),12,MUTED));history.addView(lineRow);
                View line=new View(this);line.setBackgroundColor(EDGE);history.addView(line,new LinearLayout.LayoutParams(-1,dp(1)));
            }
        }
    }
    private final class Meter extends View {
        private final Paint paint=new Paint(Paint.ANTI_ALIAS_FLAG);private final float[] bars=new float[40];private boolean active;
        Meter(){super(MainActivity.this);setContentDescription("麦克风实时音量");}
        void feed(float value,boolean listening){System.arraycopy(bars,1,bars,0,bars.length-1);bars[bars.length-1]=value;active=listening;invalidate();}
        @Override protected void onDraw(Canvas canvas){super.onDraw(canvas);float gap=dp(4),width=(getWidth()-gap*(bars.length-1))/bars.length;float center=getHeight()/2f;
            for(int i=0;i<bars.length;i++){float height=Math.max(dp(3),bars[i]*getHeight()*0.8f);paint.setColor(active?TEAL:EDGE);paint.setAlpha(active?80+(int)(175f*i/bars.length):255);float left=i*(width+gap);canvas.drawRoundRect(left,center-height/2,left+width,center+height/2,dp(4),dp(4),paint);}
        }
    }
}
