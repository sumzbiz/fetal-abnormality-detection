# Checklist for Preethi's laptop

Preethi's laptop, from her Settings > System > About screen: HP Pavilion 14, 12th Gen Intel Core
i5-1235U, 16 GB RAM, 64-bit Windows 11, with Edge and Chrome installed. That is comfortably above
what the app needs (any 64-bit Windows 10 or 11 laptop), so it should run as it is; this checklist
confirms it. Run it once, a few days before Review 2. It takes about 15 minutes. Note anything that
does not happen as described, and send it back with the items under "Send back".

## Before you start

- [ ] Note the screen settings: Settings > System > Display, then **Display resolution** and
      **Scale** (for example 1920 × 1080 and 150 %).
- [ ] Plug in the charger.
- [ ] Copy `FetalScanCheck_offline.zip` to the laptop; a pen drive is easiest. The offline
      package needs no internet at all, so college Wi-Fi restrictions cannot block the set-up.

## Set up

1. Right-click the zip, choose Properties, tick **Unblock** if it is shown, and click OK. Then
   right-click it again, choose **Extract All...** and extract to `C:\FetalScanCheck`. Avoid
   OneDrive folders (on many laptops the Desktop and Documents sync to OneDrive).
2. Open the extracted folder and double-click `start.bat`. If "Windows protected your PC"
   appears, click **More info**, then **Run anyway**.
3. Wait for the first start to finish; it sets up Python and the packages inside the folder.
   - [ ] The browser opens at <http://127.0.0.1:8000> and the top right says the model is
         ready, with a green dot.
   - [ ] Note how long the first start took.
   - If the window says the **Microsoft Visual C++ Redistributable** is missing, install it
     from the link it shows (it needs administrator rights), then run `start.bat` again.
   - If Windows says **Smart App Control** blocked a file, stop there and send a photo of the
     message. Do not change any security setting.
   - If anything else fails, keep the window's text and the files in `logs\`.
4. Double-click `make_desktop_icon.bat`.
   - [ ] A **FetalScan Check** icon appears on the desktop.
   - [ ] Double-clicking the icon opens the app in the browser (it is already running, so this
         takes a second).

## Try it

5. Click the second **Normal** sample (a sample is analysed as soon as you click it).
   - [ ] Within a few seconds: "Model suggests Normal", a green "Matches the dataset label",
         a confidence ring, a green "No referral suggested by the model" box, the top three
         classes and a heatmap.
   - [ ] The scan, that green box and the **Download report (PDF)** button all fit on the screen
         without scrolling. If something is cut off, take a screenshot (Windows + Shift + S).
6. Click the **Arachnoid cyst** sample.
   - [ ] An amber "Refer to fetal medicine specialist" box and a "Plane" line (for example
         Trans-thalamic).
   - [ ] Click **Steps** above the scan, then the play button: five pictures follow, from the
         uploaded image to the heatmap, each with a sentence under the scan.
7. Click **Add patient details to the report**, type a made-up reference such as TEST-1, then
   click **Download report (PDF)**.
   - [ ] A PDF with the reference, the scan, the heatmap, the result, the disclaimer and lines
         for the clinician's name, signature and remarks.
8. Click the **Abdomen (not a brain view)** sample.
   - [ ] The app says it is not a fetal brain plane and does not classify it.
9. Open **History**, **Model performance** and **About**.
   - [ ] Each page loads and nothing overlaps or is cut off.
   - [ ] The moon button at the top right switches to the dark theme and back.
   - [ ] F11 shows the app full screen; F11 again leaves full screen.
10. Copy the address into the other browser (Chrome or Edge) and repeat step 5.
    - [ ] It works in both.

## Speed and restart

11. Double-click `stop.bat`.
    - [ ] It says "FetalScan Check has stopped."
12. Double-click `benchmark.bat` and wait for it to finish.
    - [ ] `logs\benchmark.txt` shows a median under 2 seconds per scan.
13. Start the app again with the desktop icon.
    - [ ] The app is ready within a few seconds, without setting up again.

## Practise the demo

14. Open `DEMO_SCRIPT.pdf` in the app folder and go through the demo once, in order. It lists
    what to click, what to say at each step, and short answers to likely questions.

## On the day

- Start the app with the desktop icon before the review begins, keep the laptop plugged in, and
  press F11 for full screen.
- After the first start the app needs no internet, so a missing connection on the day does not
  matter.
- Wording to keep: the model *suggests*; the clinician decides. It is a research prototype,
  not a diagnostic device.

## Send back

- The display resolution and scale, and the first-start time.
- `logs\benchmark.txt`.
- If anything failed: the window's text or a photo of it, `logs\setup.log` and
  `logs\server.log`.
