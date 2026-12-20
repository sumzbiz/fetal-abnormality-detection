# Checklist for the demo laptop

Run this once on the laptop that will be used for Review 2, a few days before, with internet.
It takes about 15 minutes. Note anything that does not happen as described, and send it back
with the items under "Send back".

## Before you start

- [ ] Note the laptop's processor, memory and Windows version (Settings > System > About).
- [ ] Copy `FetalScanCheck.zip` to the laptop. Use `FetalScanCheck_offline.zip` instead if the
      laptop has no internet at all.

## Set up

1. Right-click the zip, choose Properties, tick **Unblock** and click OK. Then right-click it
   again, choose **Extract All...** and extract to `C:\FetalScanCheck`. Avoid OneDrive folders
   (on many laptops the Desktop and Documents sync to OneDrive).
2. Open the extracted folder and double-click `start.bat`. If "Windows protected your PC"
   appears, click **More info**, then **Run anyway**.
3. Wait for the first start to finish; it sets up Python and the packages inside the folder.
   - [ ] The browser opens at <http://127.0.0.1:8000> and the top right says the model is
         ready, with a green dot.
   - [ ] Note how long the first start took.
   - If the window says the **Microsoft Visual C++ Redistributable** is missing, install it
     from the link it shows (it needs administrator rights), then run `start.bat` again.
   - If anything else fails, keep the window's text and the files in `logs\`.

## Try it

4. Click the second **Normal** sample (a sample is analysed as soon as you click it).
   - [ ] Within a few seconds: "Model suggests Normal", a confidence ring, the top three
         classes, a heatmap and a green "No referral suggested by the model" box.
5. Click the **Arachnoid cyst** sample.
   - [ ] An amber "Refer to fetal medicine specialist" box, a "Plane" line (for example
         Trans-thalamic) and a box giving the dataset's label for this sample.
   - [ ] Click **Steps** above the scan, then the play button: five pictures follow, from the
         uploaded image to the heatmap, each with a sentence under the scan.
6. Click **Add patient details to the report**, type a made-up reference such as TEST-1, then
   click **Download report (PDF)**.
   - [ ] A PDF with the reference, the scan, the heatmap, the result, the disclaimer and lines
         for the clinician's name, signature and remarks.
7. Click the **Abdomen (not a brain view)** sample.
   - [ ] The app says it is not a fetal brain plane and does not classify it.
8. Open **History**, **Model performance** and **About**.
   - [ ] Each page loads and nothing overlaps or is cut off at this laptop's screen size.
   - [ ] The moon button at the top right switches to the dark theme and back.
9. Copy the address into the other browser (Chrome or Edge) and repeat step 4.
   - [ ] It works in both.

## Speed and restart

10. Double-click `stop.bat`.
    - [ ] It says "FetalScan Check has stopped."
11. Double-click `benchmark.bat` and wait for it to finish.
    - [ ] `logs\benchmark.txt` shows a median under 2 seconds per scan.
12. Double-click `start.bat` again.
    - [ ] The app is ready within a few seconds, without setting up again.

## On the day

- Start the app before the review begins and keep the laptop on mains power.
- After the first start the app needs no internet, so a missing connection on the day does not
  matter.
- Wording to keep: the model *suggests*; the clinician decides. It is a research prototype,
  not a diagnostic device.

## Send back

- The laptop details and the first-start time.
- `logs\benchmark.txt`.
- If anything failed: the window's text, `logs\setup.log` and `logs\server.log`.
