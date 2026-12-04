const imageUpload = document.getElementById("upload-img");
const container = document.getElementById("img-container");

imageUpload.addEventListener("change", displayImg);

function displayImg() {
    const file = imageUpload.files[0];
    if (!file) return;

    const image = document.createElement("img");
    image.src = URL.createObjectURL(file);
    console.log(image);
    image.onload = () => URL.revokeObjectURL(image.src); // frees the memory once it has loaded
    container.appendChild(image);
};