## Analyze
Display all aircraft's size normalized by their largest 3D cardinal dimension (dimension along x, y or z) as well as normalized by the map dimension so we see small aircraft on large maps in the overview still and add a setting where we can set the aircraf size in the map.

## Flight End menu
Should use the same enter or throttle above 50% and to 0 (below 5%) again instead of what is currently implemneted. Keep the reset button functionality, but make it to 'ctrl' + 'R' since 'r' seems to already be taken. 

## Flight bar
- get rid of the inflight aircraft choice dropdown, it's an artifact of earlier versions. 

## Aircraft menu / Controlls
I want you to add the option to write custom scripts to controll an aircraft and terefore introduce signal channels. This would work similar to ROS2 channels with functions that can publish channels and others that can subscribe to them (remote controlls, aircraft telemetry or sensors, aircraft position, noisy or perfect, trajectory or proximity to objects) and I'm therefore uncertain if it makes sense to implement this all ourselves or if it makes sense to include something ROS2 like into this project?