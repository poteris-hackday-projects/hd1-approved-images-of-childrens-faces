const imageUpload = document.getElementById('upload-img');
const container = document.getElementById('img-container');
const result = document.getElementById('pass-or-fail-p');
let currentUpload = 0;

function showResult(message, state = '') {
    result.replaceChildren();
    result.dataset.state = state;
    if (state === 'pass' || state === 'fail') {
        const icon = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
        icon.classList.add('result-face');
        icon.setAttribute('viewBox', '0 0 48 48');
        icon.setAttribute('aria-hidden', 'true');
        icon.innerHTML = `
            <circle cx="24" cy="24" r="21" />
            <circle class="face-eye" cx="17" cy="19" r="2" />
            <circle class="face-eye" cx="31" cy="19" r="2" />
            <path d="${state === 'pass' ? 'M 14 28 Q 24 40 34 28' : 'M 14 35 Q 24 23 34 35'}" />
        `;
        result.appendChild(icon);
    }
    const text = document.createElement('span');
    text.textContent = message;
    result.appendChild(text);
}

imageUpload.addEventListener('change', async () => {
    const upload = ++currentUpload;
    container.replaceChildren();
    const file = imageUpload.files[0];
    if (!file) {
        result.replaceChildren();
        result.dataset.state = '';
        return;
    }

    const image = document.createElement('img');
    image.alt = 'Selected image';
    image.src = URL.createObjectURL(file);
    image.onload = image.onerror = () => URL.revokeObjectURL(image.src);
    container.appendChild(image);
    showResult('Checking the image. The first check may take a few minutes while models load.');

    try {
        const response = await fetch('/check', {
            method: 'POST',
            headers: { 'Content-Type': file.type || 'application/octet-stream' },
            body: file
        });
        const data = await response.json();
        if (upload !== currentUpload) return;
        if (!response.ok) throw new Error(data.error || 'The check failed.');
        if (!data.faces_found) {
            showResult('No face found.');
        } else if (data.face_visible) {
            showResult('FAIL: Face visible', 'fail');
        } else {
            showResult('PASS: Face not sufficiently visible', 'pass');
        }
    } catch (error) {
        if (upload === currentUpload) showResult(error.message || 'Could not reach the server.');
    }
});
