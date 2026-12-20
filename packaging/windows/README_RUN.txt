FetalScan Check - how to run it
===============================

FetalScan Check looks at one axial fetal brain ultrasound image and suggests whether it shows
a normal brain or one of 15 anomalies, with a heatmap of where it looked and advice on whether
to refer. It is a research prototype for decision support, not a diagnostic device: the model
suggests, the clinician decides.

Everything runs on this computer. Nothing is sent over the internet, and uploaded images are
not stored.


Start
-----
1. Extract the whole zip first: right-click the zip, choose "Extract All...", then open the
   extracted folder. Do not run the files from inside the zip.
   Good places: C:\FetalScanCheck or your Documents folder. Avoid OneDrive and network folders.
2. Double-click start.bat.
   - The first start sets up Python and the packages inside this folder. With the normal
     package this needs the internet and takes a few minutes (about 110 MB of downloads).
     The offline package needs no internet.
   - Later starts take a few seconds.
3. Your browser opens at http://127.0.0.1:8000 . If it does not, type that address into
   Chrome or Edge yourself.
4. Upload a scan (or pick one of the samples) and press "Analyse scan".


Desktop icon
------------
Double-click make_desktop_icon.bat once. It puts a "FetalScan Check" icon on the desktop;
double-clicking that icon starts the app, the same as start.bat. If you move this folder,
run make_desktop_icon.bat again.


Stop
----
Double-click stop.bat, or close the window called "FetalScan Check server".


If Windows warns you
--------------------
- "Windows protected your PC" (SmartScreen): click "More info", then "Run anyway".
  To avoid the warning, right-click the zip before extracting it, choose Properties,
  tick "Unblock" and click OK.
- A firewall question: the app only listens on this computer (127.0.0.1), so you can
  click Cancel; it still works.


If something goes wrong
-----------------------
- "Port 8000 is used by another program": close that program or restart the computer.
- Set-up failed: check the internet connection and run start.bat again, or use the
  offline package. The details are in logs\setup.log.
- "Missing the Microsoft Visual C++ Redistributable": download and install it from
  Microsoft (https://aka.ms/vc14/vc_redist.x64.exe, the x64 file; it needs administrator
  rights), then run start.bat again.
- The page says the server is not running: run start.bat again.
- To start completely fresh, delete the .venv folder and run start.bat.


For the review
--------------
DEMO_SCRIPT.pdf lists what to click during a demonstration, what to say at each step, and
short answers to likely questions. Print it or keep it open on a phone.
On a small screen, press F11 in the browser for full screen (F11 again leaves it).


Speed test
----------
benchmark.bat measures how long one analysis takes on this computer and saves the result
in logs\benchmark.txt. The target is under 2 seconds per scan.


What is in this folder
----------------------
start.bat, stop.bat, benchmark.bat  start, stop and time the app
make_desktop_icon.bat               puts a FetalScan Check icon (fetalscan.ico) on the desktop
DEMO_SCRIPT.pdf                     what to click and say in a demonstration
app\, fetalscan\                    the program (Python) and the built web interface
models\                             the trained models (ONNX) and their settings
reports\                            the measured results shown on the "Model performance" page
samples\                            a few test images for trying the app (see ATTRIBUTION.txt)
tools\uv.exe                        installs Python and the packages into this folder
requirements-runtime.txt            the exact package versions, with checksums
userdata\                           created on first use: the audit log (no images)
logs\                               set-up and server logs


Data and licences
-----------------
The models were trained on public data:
- "Fetal Brain Abnormalities Ultrasound", Roboflow Universe (workspace hritwik-trivedi-gkgrv),
  https://universe.roboflow.com/hritwik-trivedi-gkgrv/fetal-brain-abnormalities-ultrasound
  licensed under CC BY 4.0.
- FETAL_PLANES_DB, Burgos-Artizzu et al., Scientific Reports 10, 10200 (2020),
  Zenodo doi:10.5281/zenodo.3904280, licensed under CC BY 4.0.
uv (tools\uv.exe) is by Astral, licensed under MIT or Apache-2.0.

Project: Deep Learning Based Fetal Abnormality Detection Using Ultrasound.
Preethi D (24BDS042, III DS-A), Department of Computer Technology and Data Science,
Sri Krishna Arts and Science College, Coimbatore.
