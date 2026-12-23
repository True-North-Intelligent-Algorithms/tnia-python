// Starch granules: four classes
// Black outside the eyepiece, then background, grain contour (the dark rim)
// and grain interior. The general trend of the background is divided out
// with filters much bigger than a grain, the result is smoothed a little,
// and two thresholds (Otsu with three classes) split it into the classes.
// Holes in the interior are filled: small, regular ones, and any inside a
// thick interior. Thin appendages come off the interior, and each piece of
// interior with contour around at least half of it is a grain (Count
// Masks), if it is 50 px or more or has contour around 80% of it.
// Run it on the open image; with an argument (a file path), it saves the
// grains there, and the classes next to them, instead of showing them. It
// turns on Black Background.
//
out=getArgument();
setOption("BlackBackground",true);
setBatchMode(true);
run("Duplicate...","title=cpy");
run("8-bit");
// the eyepiece is the selection, if there is one; outside it becomes background
eye=selectionType()>0;
if (eye) {
  getSelectionCoordinates(ex,ey);
  m=getValue("Median");
  run("Make Inverse");
  run("Set...","value="+m);
}
run("Select None");
// 1. background: divide out the general trend
run("Duplicate...","title=trend");
run("Maximum...","radius=40");
run("Minimum...","radius=40");
run("Gaussian Blur...","sigma=20");
imageCalculator("Divide create 32-bit","cpy","trend");
run("Multiply...","value=200");
setMinAndMax(0,255);
run("8-bit");
rename("flat");
close("cpy");
close("trend");
// 2. smooth: cleans up speckle, keeps the contours sharp
run("Median...","radius=2");
// 3. two thresholds: contour up to rim, interior up to bg, background above
getHistogram(v,h,256);
n=0; s=0;
for (i=0;i<256;i++) {n+=h[i]; s+=i*h[i];}
best=0; n1=0; s1=0;
for (t1=0;t1<254;t1++) {
  n1+=h[t1]; s1+=t1*h[t1]; n2=0; s2=0;
  for (t2=t1+1;t2<255;t2++) {
    n2+=h[t2]; s2+=t2*h[t2]; n3=n-n1-n2; s3=s-s1-s2;
    if (n1>0 && n2>0 && n3>0) {
      b=s1*s1/n1+s2*s2/n2+s3*s3/n3;
      if (b>best) {best=b; rim=t1; bg=t2;}
    }
  }
}
print("contour up to "+rim+", interior up to "+bg+", background above");
// the classes: 0 outside, 1 background, 2 contour, 3 interior
run("Duplicate...","title=classes");
changeValues(0,rim,2);
changeValues(rim+1,bg,3);
changeValues(bg+1,255,1);
if (eye) {
  makeSelection("polygon",ex,ey);
  run("Make Inverse");
  run("Set...","value=0");
  run("Select None");
}
// 4. fill the holes in the interior: background enclosed by interior becomes
// interior (the contour is left as it is)
run("Duplicate...","title=inside");
setThreshold(3,3);
run("Convert to Mask");
run("Fill Holes");
selectImage("classes");
run("Duplicate...","title=holes");
setThreshold(1,1);
run("Convert to Mask");
imageCalculator("AND","holes","inside");
// only small, regular holes: the bright centres of grains, not the gaps
// between grains that the interiors around them happen to close in
run("Analyze Particles...","size=0-100 circularity=0.50-1.00 show=Masks");
rename("small");
// and holes of any size inside a thick interior: still closed in once the
// interior within 2 px of a contour is taken away (a gap between grains is
// closed in only by the thin halo next to the contours)
selectImage("classes");
run("Duplicate...","title=core");
setThreshold(3,3);
run("Convert to Mask");
selectImage("classes");
run("Duplicate...","title=near");
setThreshold(2,2);
run("Convert to Mask");
run("Maximum...","radius=2");
imageCalculator("Subtract","core","near");
selectImage("core");
run("Fill Holes");
imageCalculator("AND","core","holes");
imageCalculator("OR","small","core");
selectImage("small");
run("Divide...","value=127.5");
imageCalculator("Add","classes","small");
close("inside");
close("holes");
close("small");
close("core");
close("near");
// 5. take the thin appendages off the interior, the halo rings just outside
// the contour among them (an open of radius 2); they become background
selectImage("classes");
run("Duplicate...","title=interior");
setThreshold(3,3);
run("Convert to Mask");
run("Duplicate...","title=opened");
run("Minimum...","radius=2");
run("Maximum...","radius=2");
imageCalculator("Subtract","interior","opened");
selectImage("interior");
run("Divide...","value=127.5");
imageCalculator("Subtract","classes","interior");
close("interior");
selectImage("classes");
r=newArray(256); g=newArray(256); b=newArray(256);
r[1]=235; g[1]=235; b[1]=225;
r[2]=30;  g[2]=60;  b[2]=200;
r[3]=240; g[3]=160; b[3]=30;
setLut(r,g,b);
// 6. each piece of interior left gets its own number
selectImage("opened");
run("Analyze Particles...","size=5-Infinity show=[Count Masks] clear");
rename("pieces");
print(nResults+" pieces of interior");
// 7. keep the pieces that have contour around them: half or more of the
// ring of pixels just outside the piece is contour (debris has contour on
// one side at most), and 50 px or more, unless 80% of the ring is contour
// (the small interior of a dark grain)
selectImage("pieces");
run("Duplicate...","title=ring");
run("Maximum...","radius=1");
selectImage("pieces");
run("Duplicate...","title=outside");
setThreshold(0,0);
run("Convert to Mask");
run("Divide...","value=255");
run("16-bit");
imageCalculator("Multiply","ring","outside");
selectImage("ring");
getHistogram(v,all,65536);
selectImage("classes");
run("Duplicate...","title=contour");
setThreshold(2,2);
run("Convert to Mask");
run("Divide...","value=255");
run("16-bit");
imageCalculator("Multiply","contour","ring");
selectImage("contour");
getHistogram(v,blue,65536);
selectImage("pieces");
getHistogram(v,area,65536);
n=getValue("Max");
for (i=1;i<=n;i++)
  if (blue[i]<0.5*all[i] || (area[i]<50 && blue[i]<0.8*all[i])) changeValues(i,i,0);
// the grains: the pieces kept, numbered again 1, 2, 3, ...
setThreshold(1,65535);
run("Convert to Mask");
run("Analyze Particles...","show=[Count Masks] clear");
rename("grains");
close("pieces");
close("ring");
close("outside");
close("contour");
close("opened");
print(nResults+" grains: pieces of interior with contour around them");
luts=getList("LUTs");
for (i=0;i<luts.length;i++)
  if (luts[i]=="glasbey_on_dark") run("glasbey_on_dark");
if (out!="") {
  saveAs("Tiff",out);
  close();
  selectImage("classes");
  saveAs("Tiff",replace(out,".tif","_classes.tif"));
  close();
  close("flat");
} else
  setBatchMode(false);
//
