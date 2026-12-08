#!/system/bin/sh
# Bind-mount the verified RKNN runtime (v2.3.2) over the empty vendor library.
# The vendor partition is almost full, so the library itself must stay in /data.
mount -o remount,rw /vendor
if [ ! -e /vendor/lib64/librknnrt.so ]; then
  touch /vendor/lib64/librknnrt.so
fi
mount --bind /data/local/tmp/seaships_demo/librknnrt.so /vendor/lib64/librknnrt.so
# Use the matching rknn_server 2.3.2 for RKNN Toolkit2 connect-board debugging.
if [ ! -e /vendor/bin/rknn_server ]; then
  touch /vendor/bin/rknn_server
fi
mount --bind /data/local/tmp/rknn_server_232 /vendor/bin/rknn_server
mount -o remount,ro /vendor
# Restart so init picks up the bind-mounted 2.3.2 binary.
setprop ctl.restart rknn_server
