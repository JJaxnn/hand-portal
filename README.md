# Hand Portal

Webcam effects you control with your hands. Hold up both hands, and the space
between your thumbs and index fingers turns into a window where the picture
looks different. Or put a black hole there instead.

Runs on Windows, no TouchDesigner needed. The idea comes from
[this color portal tutorial](https://www.youtube.com/watch?v=uTyXW1rDakA), which is Mac only.

## Download

Grab `HandPortal-windows.zip` from the [releases page](https://github.com/JJaxnn/hand-portal/releases), unzip it somewhere and run
`HandPortal.exe`. Keep the files next to the exe, it needs them. The exe isn't
signed, so Windows may ask whether you're sure.

You need a webcam and a GPU with OpenGL 3.3, which is pretty much anything from
the last ten years.

## What it does

**Portal** with nine fills: color bands, thermal, neon edges, kaleidoscope,
halftone, glass, rewind (the last second and a half), slit scan and space.
*Frame* stretches it between two hands, *Web* wraps it around all your fingertips
and works with one hand too.

**Black hole** with a disk of glowing gas. The light is traced per pixel, so the
disk shows up above and below the shadow like it should. With two hands it sits
between them and gets bigger and brighter as you pull them apart. With one hand it
floats above your fingers. Close your hands to squeeze it down and freeze it, open
them again and it goes off. *Bend room* sets how much it distorts what's behind it.

**Hand tracking view** with all 21 joints per hand, left and right labels and the
detected gesture.

**Virtual camera** to use it in Discord, Zoom, a browser or OBS. This goes through the
camera driver that comes with [OBS Studio](https://obsproject.com), so that needs to be
installed, but it doesn't have to be running. Switch it on here, then pick
"OBS Virtual Camera" in the other program.

There's also lightning between your fingertips, sparks that get pulled into the
black hole, spinning circles on your palms, light painting (pinch to draw), snapshots
and video recording. Those end up in `Pictures\Hand Portal`
and `Videos\Hand Portal`.

## Keys

| Key | |
| --- | --- |
| 1 - 9 | portal fill |
| P | portal on/off |
| B | black hole on/off |
| T | tracking view on/off |
| V | virtual camera on/off |
| X | shuffle the look |
| C | clear the light painting |
| M | mirror |
| S | snapshot |
| R | start/stop recording |
| H | hide the panel |
| F11 | full screen |

With gesture control switched on, holding a peace sign goes to the next fill and
holding up rock horns toggles the black hole.

## Running from source

Python 3.12:

```
pip install -r requirements.txt
python -m handportal
```

`python -m handportal --video clip.mp4` uses a video file instead of the webcam.

To build the exe:

```
pip install -r requirements-dev.txt
pyinstaller packaging/handportal.spec
```

If you get "filename or extension is too long" when importing something, move the
folder closer to the drive root. Some of the DLLs have long paths.

## How it works

Three threads: one reads the camera, one runs MediaPipe on the newest frame, one
draws. None of them wait for each other, so a slow camera doesn't slow down the
animation. The picture on screen is the one that was last tracked rather than the
very newest. That's about 20 ms of delay, but the effects stay on your fingers.

Landmarks go through a [One Euro filter](https://gery.casiez.net/1euro/), which
is steady when you hold still and quick when you move. Everything visual is in
`handportal/shaders`.

On a Ryzen 3 3100 and a GTX 780, tracking takes about 22 ms for two hands. The black
hole is the expensive part at roughly 9 ms of GPU time in 720p, everything else stays
under 2 ms. On slower cards it lowers its own precision to keep the frame rate up.

The camera image never leaves your computer, unless you send it somewhere with the
virtual camera.

## License

MIT. The hand model in `handportal/assets` is Google's
[MediaPipe Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker),
Apache 2.0.
