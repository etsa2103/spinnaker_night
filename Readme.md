python3 hd.py --mode hdr --exposure-sec 0 --hdr-stops 5   --pixel-format RGB8 --out hdr.tiff --out-dir brackets --tonemap reinhard --gamma 2.4
roslaunch spinnaker_night spinnaker_night.launch 
rostopic pub /jackal_teleop/trigger std_msgs/UInt8 "data: 1"
