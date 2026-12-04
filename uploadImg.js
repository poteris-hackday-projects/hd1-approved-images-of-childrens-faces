const imageUpload = document.getElementById('upload-img');
const folderUpload = document.getElementById('upload-folder');
const container = document.getElementById('img-container');
const progress = document.getElementById('pass-or-fail-p');
const previews = new Set();

imageUpload.addEventListener('change', checkSelection);
if ('webkitdirectory' in folderUpload) {
    document.getElementById('folder-picker').hidden = false;
    folderUpload.addEventListener('change', checkSelection);
}

function isImage(file) {
    return file.type.startsWith('image/') ||
        /\.(avif|bmp|gif|heic|heif|ico|jpe?g|png|tiff?|webp)$/i.test(file.name);
}

function addPhoto(file) {
    const row = document.createElement('li');
    const name = document.createElement('strong');
    name.textContent = file.webkitRelativePath || file.name;

    const details = document.createElement('div');
    const status = document.createElement('p');
    status.textContent = 'Checking…';
    details.append(name, status);

    const preview = URL.createObjectURL(file);
    previews.add(preview);
    const image = document.createElement('img');
    image.alt = '';
    image.loading = 'lazy';
    image.onload = image.onerror = () => {
        URL.revokeObjectURL(preview);
        previews.delete(preview);
    };
    image.src = preview;
    row.append(image, details);
    container.appendChild(row);
    return status;
}

async function checkPhoto(file, status) {
    try {
        const response = await fetch('/check', {
            method: 'POST',
            headers: { 'Content-Type': file.type || 'application/octet-stream' },
            body: file
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || 'The check failed.');
        if (!data.faces_found) {
            status.textContent = 'No face found.';
        } else {
            status.textContent = data.face_visible ? 'FAIL: Face visible' :
                'PASS: Face not sufficiently visible';
        }
    } catch (error) {
        status.textContent = `Could not check this photo. ${error.message || ''}`.trim();
    }
}

async function checkSelection(event) {
    const picker = event.currentTarget;
    const selected = Array.from(picker.files);
    if (selected.length === 0) return;

    const files = picker === folderUpload ? selected.filter(isImage) : selected;
    const skipped = selected.length - files.length;
    const skippedNote = skipped ? ` Skipped ${skipped} non-image file(s).` : '';
    imageUpload.value = '';
    folderUpload.value = '';
    container.replaceChildren();
    for (const preview of previews) URL.revokeObjectURL(preview);
    previews.clear();

    if (files.length === 0) {
        progress.textContent = 'No photos found in that folder.';
        return;
    }

    imageUpload.disabled = true;
    folderUpload.disabled = true;
    try {
        for (const [index, file] of files.entries()) {
            const firstCheckNote = index === 0 ? ' The models may take a few minutes to load.' : '';
            progress.textContent = `Checking photo ${index + 1} of ${files.length}.${firstCheckNote}`;
            await checkPhoto(file, addPhoto(file));
        }
        progress.textContent = `Finished processing ${files.length} ${files.length === 1 ? 'photo' : 'photos'}.${skippedNote}`;
    } finally {
        imageUpload.disabled = false;
        folderUpload.disabled = false;
    }
}
