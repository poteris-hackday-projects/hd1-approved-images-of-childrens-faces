const imageUpload = document.getElementById('upload-img');
const container = document.getElementById('img-container');
const result = document.getElementById('pass-or-fail-p');
let currentUpload = 0;

imageUpload.addEventListener('change', async () => {
    const upload = ++currentUpload;
    container.replaceChildren();
    const file = imageUpload.files[0];
    if (!file) {
        result.textContent = '';
        return;
    }

    const image = document.createElement('img');
    image.alt = 'Selected image';
    image.src = URL.createObjectURL(file);
    image.onload = image.onerror = () => URL.revokeObjectURL(image.src);
    container.appendChild(image);
    result.textContent = 'Checking the image. The first check may take a few minutes while models load.';

    try {
        const response = await fetch('/check', {
            method: 'POST',
            headers: { 'Content-Type': file.type || 'application/octet-stream' },
            body: file
        });
        const data = await response.json();
        if (upload !== currentUpload) return;
        if (!response.ok) throw new Error(data.error || 'The check failed.');
        result.textContent = !data.faces_found ? 'No face found.' :
            data.face_visible ? 'FAIL: Face visable' :
            'PASS: Face not sufficiently visible';
    } catch (error) {
        if (upload === currentUpload) result.textContent = error.message || 'Could not reach the server.';
    }
});
