# Wind Tunnel
- for the flow visualization, generate pairs of flow streams that go above and below the wing in alternating patterns. 
- In the mesh visualization for the level, along and across meshes, remove the movable bar in the window  below the mesh and instead add handles in the window itself that we can drag and drop to where they are needed.
- The mesh visualization as well as the flow visualization should show the computational domain (boundaries)
- How does the quick estimate of the aerodynamics work?
- I want the control surface deflection to be an actual 3D body in the mesh generation process and simulation. So yes, we do need to have one surface body for each simulation step. 
- Currently we only run the simulation for one speed. I believe it could be computationally significantly beneficial if we re-ran runs with different speeds but the same mesh after each other in increasing speed order basing each run on the result of the last run scaled by the speed difference. This way we only need to find the difference between the speeds and not calculate the whole field anew. 
- The wind-tunnel deserves it's own section in My Aircraft. There, I want to have a separate mesh generation section, followed by the calculation points section and the Results with the Curves about the center of gravity section
- The mesh-generation should get it's own progress bar at the bottom of the section.
- The mesh must be visible before we start a run. If it's a batch run, the mesh of the first run gets displayed. In the run section of the windtunnel, I would like to be able to set up which experiments get run.
- The aircraft control surfaces are currently cut and moved as well as smoothed. That means that the tips of the elevons, ailareons and other surfaces, get smoothed to the rest of the wing. This is optimistic because it's not realistic and not what happens on a real aircraft. There, the borders of the elevon protrute significantly from the wing, which may cause turbulence.


# Main screen
- If an Aircraft is loading, we can neither access the aircraft choice window nor the map chooser, which makes no sense. A lot of functionality is frozen while we wait for the aircraft or the map to load. To freeze the flying makes sense, but not to freeze the map/aircraft choice. The intended behaviour would be that the loading ring does appear in the main window in the aircraft image field or in the Aircraft page on the respective aircraft, but not freeze the map choice or choosing another aircraft (in which case the loading of the old aircraft would fall away anyways)


# Aircraft
- Please write a few more default aircraft, preferrably ones that already are designed and stable. I would like three more planes, possibly a bit more aggressive than the current aerosonde. They should all be model aircraft under 2m wingspan.
- Write at least one more model aircraft as a 'my aircraft' if you can find .stl's of one online and test it in the wind-tunnel. Then port the results so I can see them on my browser as well.


# Maps
I would like for you to create two more maps for the above aircraft. Make sure they are not too hard. The city for example is not flyable for me. This may be good, but please make it as hard as the canyon and not much harder.

# Review
- In the review window, Please display the map half-opaque in the 3D view (with a setting to make it more or less opaque)
- In the trajectory list, alongside select all and unselect all, please make a button 'select finished' that only selects runs that finished from start to finish.
- Change the logging behaviour: stop logging after a crash and denote the crash in the review. Also only start logging for 'races' when the aircraft passes through the start gate.