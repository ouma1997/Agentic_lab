---
name: manual-segmentation
description: Use when automatic segmentation (for example organoid-morphometrics) still misses, merges or cuts objects after tuning and a researcher is in the conversation. The researcher outlines the objects by clicking on the image in the browser, with Segment Anything as in its online demo; the label mask goes back to the measuring skill.
metadata:
  include_tools: run_skill_script
---

# Manual segmentation

For images that automatic segmentation (for example `organoid-morphometrics`) still gets wrong after
tuning, when a researcher is in the conversation. Not a way around tuning: try the automatic settings first.

1. **Start one page for all the images to fix:**
   `annotate.py <image> [<image> ...] --out <labels> [<labels> ...] --masks <start> [<start> ...]`,
   one `--out` per image (`<folder>/<stem>_manual_masks.tif`) and one start per image (`-` for none).
   - Give the image exactly as it was segmented, so the labels line up (organoid-morphometrics:
     `<stem>_input.tif` in its `--out` folder, with the best attempt's labels, `<stem>_masks_<attempt>.tif`, as `--masks`;
     the researcher then fixes only the mistakes).
   - The script returns at once with the page address. The page runs until the researcher presses
     Finish, or for `--hours` (4) without activity. The first start downloads the model (375 MB).
   - The page opens at the first image without saved labels, and an image with saved labels starts
     from them, so a closed page can be started again to resume.
2. **Hand over.** Give the researcher the address, the `ssh -L` line the script prints (for working
   from another computer), and what is wrong with each image. On the page:
   - left click inside an object, right click outside it, until the blue outline fits;
   - Enter adds it (an outline replaces any object it covers more than half of);
   - D, then a click, deletes a wrong object;
   - S saves the image; Next and Previous (N, P) save it too and move between images;
   - Finish saves and closes the page.

   Ask them to tell you when they have finished, and wait.
3. **Use the labels.** Check that each `<stem>_manual_masks.json` exists (objects, clicks, minutes).
   - In organoid-morphometrics, record them as one more attempt:
     `segment.py <image> --out <folder> <the options of the other attempts> --masks <folder>/<stem>_manual_masks.tif`.
     It prints the quality numbers and writes an overlay; open the overlay. Then run `measure.py`.
   - Report that the image was labelled by hand, by whom, and how many objects.
