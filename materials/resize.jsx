// Function to resize and add white space
function resizeCanvas(image) {
    var originalWidth = image.width;
    var originalHeight = image.height;
    
    // Determine the larger dimension
    var newWidth, newHeight;
    if (originalWidth > originalHeight) {
        newWidth = 600;
        newHeight = Math.round((originalHeight / originalWidth) * 600);
    } else {
        newHeight = 600;
        newWidth = Math.round((originalWidth / originalHeight) * 600);
    }
    
    // Resize the image
    image.resizeImage(newWidth, newHeight, null, ResampleMethod.BICUBIC);
    
    // Add white space to make the canvas 600x600
    var white = new SolidColor();
    white.rgb.hexValue = 'FFFFFF';
    app.backgroundColor = white;
    image.resizeCanvas(600, 600, AnchorPosition.MIDDLECENTER);
}

// Main function
function main() {
    var folder = Folder.selectDialog("Select the folder with images to process");
    var outputFolder = Folder.selectDialog("Select the folder to save resized images");
    if (folder != null) {
        var files = folder.getFiles(/\.(jpg|jpeg|png|tif|tiff)$/i);
        for (var i = 0; i < files.length; i++) {
            var file = files[i];
            var doc = open(file);
            resizeCanvas(doc);
            var saveFile = new File(outputFolder + '/' + file.name);
            var saveOptions = new JPEGSaveOptions();
            saveOptions.quality = 12;
            doc.saveAs(saveFile, saveOptions, true);
            doc.close(SaveOptions.DONOTSAVECHANGES);
        }
        alert("Batch process completed!");
    }
}

main();