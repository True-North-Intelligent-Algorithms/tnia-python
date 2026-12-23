// Starch granules, the first thing to try
// Threshold the grains, fill them, split the ones that touch, and give each
// its own number (Count Masks). Finds most grains, but much debris with them.
// Run it on the open image; with an argument (a file path), it saves the
// grains there instead of showing them. It turns on Black Background.
//
out=getArgument();
setOption("BlackBackground",true);
setBatchMode(true);
run("Duplicate...","title=cpy");
run("Select None");
run("8-bit");
run("Subtract Background...","rolling=30 light");
setAutoThreshold("Default");
run("Convert to Mask");
run("Fill Holes");
run("Watershed");
run("Analyze Particles...","size=150-5000 circularity=0.50-1.00 exclude show=[Count Masks]");
rename("grains");
close("cpy");
if (out!="") {
  saveAs("Tiff",out);
  close();
} else
  setBatchMode(false);
//
