# Segment the granules with plain ImageJ and with deep learning, and compare.
#
# Each method runs on the open image. The results come back as one stack to
# scroll through: the image, the reference mask if there is one, then each
# method's outlines, labelled with its object count and time.
#
# Each method's label image (every object its own number) is also saved, in a
# "masks" folder next to the image, so the masks can be shared.
#
# Change the settings in the list below, or put a # in front of a line to skip
# that method.

#@ ImagePlus imp

import os

from ij import IJ, ImagePlus, ImageStack, WindowManager
from ij.measure import ResultsTable
from ij.plugin.filter import RankFilters
from ij.process import Blitter
from java.awt import Color
from java.lang import System, Throwable
from net.imglib2.img.display.imagej import ImageJFunctions
from fiji_skopkit import skop

# The macros are next to this script.
HERE = os.path.dirname(__file__)


def macro(name):
    """A method that runs the macro <name>.ijm, next to this script, on the
    image. Given a file path, each macro saves its grains there: a label
    image, every grain its own number."""
    def run(imp):
        out = os.path.join(IJ.getDirectory("temp"), name + ".tif")
        WindowManager.setTempCurrentImage(imp)
        IJ.runMacroFile(os.path.join(HERE, name + ".ijm"), out)
        return IJ.openImage(out)
    return run


# ---- What to try ------------------------------------------------------------
# name, method, settings

METHODS = [
    ("ij1_naive",    macro("granules_naive"),    dict()),
    ("ij1_classes",  macro("granules_classes"),  dict()),
    ("cellpose3",    skop.segment.cellpose3,     dict(model="cyto3", diameter=30)),
    ("cellpose4",    skop.segment.cellpose4,     dict(diameter=0)),
    ("stardist",     skop.segment.stardist2d_he, dict(prob_thresh=0.5, nms_thresh=0.4)),
    ("microsam",     skop.segment.microsam,      dict(model="vit_b_lm")),
    ("microsam2",    skop.segment.microsam2,     dict(model="hvit_t_cells")),
]

# A mask to compare against, in the image's folder; skipped if it is not there.
REFERENCE = "Mask of cpy.tif"

OUTLINE_COLOR = Color.YELLOW

# ---- Nothing to change below ------------------------------------------------


def as_labels(result):
    """A method's result as a 16-bit label image: 0 background, 1, 2, ... objects."""
    if isinstance(result, ImagePlus):
        processor = result.getProcessor()
    else:  # the deep learning methods give an ImgLabeling
        processor = ImageJFunctions.wrapFloat(result.getIndexImg(), "labels").getProcessor()
    return processor.convertToShortProcessor(False)


def count(labels):
    """How many objects a label image holds."""
    return sum(1 for pixels in labels.getHistogram()[1:] if pixels > 0)


def outlined(image, labels):
    """A copy of the image (as RGB) with every object's border drawn in."""
    # A border is where the label changes from one pixel to the next.
    high = labels.convertToFloatProcessor()
    RankFilters().rank(high, 1, RankFilters.MAX)
    low = labels.convertToFloatProcessor()
    RankFilters().rank(low, 1, RankFilters.MIN)
    high.copyBits(low, 0, 0, Blitter.SUBTRACT)
    border = high.convertToByteProcessor(False)
    border.threshold(0)

    result = image.duplicate()
    result.setColor(OUTLINE_COLOR)
    result.setRoi(0, 0, result.getWidth(), result.getHeight())
    result.fill(border)
    return result


if imp.getStackSize() > 1:
    IJ.error("Try all on granules", "This script works on a single 2D image.")
else:
    info = imp.getOriginalFileInfo()
    folder = info.directory if info and info.directory else IJ.getDirectory("home")
    name = os.path.splitext(imp.getTitle())[0]
    masks = os.path.join(folder, "masks")
    if not os.path.isdir(masks):
        os.makedirs(masks)

    image = imp.getProcessor().convertToColorProcessor()
    stack = ImageStack(imp.getWidth(), imp.getHeight())
    stack.addSlice("image", image.duplicate())
    reference = os.path.join(folder, REFERENCE)
    if os.path.isfile(reference):
        mask = IJ.openImage(reference).getProcessor()
        stack.addSlice("reference: " + REFERENCE, outlined(image, mask))

    table = ResultsTable()
    for method, run, settings in METHODS:
        IJ.log("Try all: running %s ..." % method)
        start = System.currentTimeMillis()
        try:
            labels = as_labels(run(imp, **settings))
            seconds = (System.currentTimeMillis() - start) / 1000.0
            objects = count(labels)
            saved = os.path.join(masks, "%s_%s.tif" % (name, method))
            IJ.saveAsTiff(ImagePlus(method, labels), saved)
            stack.addSlice("%s - %d objects - %.1f s" % (method, objects, seconds), outlined(image, labels))
            error = ""
        except (Exception, Throwable) as problem:
            seconds = (System.currentTimeMillis() - start) / 1000.0
            objects, saved, error = 0, "", str(problem)
            stack.addSlice("%s - failed" % method, image.duplicate())
            IJ.log("Try all: %s failed: %s" % (method, error))
        table.addRow()
        table.addValue("Method", method)
        table.addValue("Objects", objects)
        table.addValue("Seconds", seconds)
        table.addValue("Mask", saved)
        table.addValue("Error", error)

    ImagePlus("Try all - " + imp.getTitle(), stack).show()
    table.show("Try all")
    IJ.log("Try all: done; masks are in " + masks)
