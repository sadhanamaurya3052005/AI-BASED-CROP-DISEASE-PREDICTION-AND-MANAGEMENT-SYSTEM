/**
 * aimodal.js — Real ML Inference via /predict API
 * Sends uploaded image to Flask backend for disease prediction
 * and updates the UI with results dynamically.
 */

document.addEventListener('DOMContentLoaded', () => {
    const dropZone = document.getElementById('dropZone');
    const fileInput = document.getElementById('imageUpload');
    const scanBtn = document.getElementById('scanBtn');

    if (fileInput) {
        fileInput.addEventListener('change', handleFile);
    }

    if (dropZone) {
        dropZone.addEventListener('dragover', e => { 
            e.preventDefault(); 
            dropZone.classList.add('dragover'); 
        });
        dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
        dropZone.addEventListener('drop', e => {
            e.preventDefault();
            dropZone.classList.remove('dragover');
            if (e.dataTransfer.files[0]) {
                fileInput.files = e.dataTransfer.files;
                handleFile();
            }
        });
    }

    if (scanBtn) {
        scanBtn.addEventListener('click', getImageInfo);
    }
});

function handleFile() {
    const fileInput = document.getElementById('imageUpload');
    const file = fileInput.files[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = e => {
        document.getElementById('uploadedImagePreview').src = e.target.result;
        document.getElementById('previewWrap').style.display = 'block';
        document.getElementById('dropZone').style.display = 'none';
        document.getElementById('scanBtn').disabled = false;
    };
    reader.readAsDataURL(file);
}

function removeImage() {
    const fileInput = document.getElementById('imageUpload');
    fileInput.value = '';
    document.getElementById('previewWrap').style.display = 'none';
    document.getElementById('dropZone').style.display = 'block';
    document.getElementById('scanBtn').disabled = true;
    document.getElementById('emptyState').style.display = 'flex';
    document.getElementById('resultContent').style.display = 'none';
    document.getElementById('info').innerHTML = ''; // Clear previous errors
}

function getImageInfo() {
    const imageUpload = document.getElementById('imageUpload').files[0];
    
    if (!imageUpload) {
        showError('Please upload an image first.');
        return;
    }

    setLoadingState(true);

    const formData = new FormData();
    formData.append('image', imageUpload);

    fetch('/predict', {
        method: 'POST',
        body: formData
    })
    .then(response => {
        if (!response.ok) {
            // Try to parse error from JSON, otherwise use status text
            return response.json().then(err => {
                throw new Error(err.error || `Server responded with status: ${response.status}`);
            }).catch(() => {
                throw new Error(`Server responded with status: ${response.status}`);
            });
        }
        return response.json();
    })
    .then(data => {
        if (data.success) {
            displayResults(data);
        } else {
            showError(data.error || 'An unknown error occurred.');
        }
    })
    .catch(error => {
        console.error('Prediction Error:', error);
        showError(error.message || 'Failed to fetch results. Check the console for more details.');
    })
    .finally(() => {
        setLoadingState(false);
    });
}

function setLoadingState(isLoading) {
    const scanBtn = document.getElementById('scanBtn');
    const spinner = document.getElementById('spinner');
    const scanIcon = document.getElementById('scanIcon');
    const scanText = document.getElementById('scanText');

    if (isLoading) {
        scanBtn.disabled = true;
        spinner.style.display = 'block';
        scanIcon.style.display = 'none';
        scanText.textContent = 'Analyzing...';
        document.getElementById('emptyState').style.display = 'none';
        document.getElementById('resultContent').style.display = 'none';
        document.getElementById('info').innerHTML = '';
    } else {
        scanBtn.disabled = false;
        spinner.style.display = 'none';
        scanIcon.style.display = 'block';
        scanText.textContent = 'Analyze Disease';
    }
}

function displayResults(data) {
    document.getElementById('emptyState').style.display = 'none';
    document.getElementById('resultContent').style.display = 'flex';

    // Badge
    const badge = document.getElementById('diseaseBadge');
    if (data.is_healthy) {
        badge.className = 'disease-badge badge-success';
        badge.innerHTML = `<i class="fas fa-check-circle"></i> Healthy`;
    } else {
        badge.className = 'disease-badge badge-danger';
        badge.innerHTML = `<i class="fas fa-bug"></i> Disease Detected`;
    }

    // Disease Name
    document.getElementById('diseaseName').textContent = data.disease.replace(/_/g, ' ');

    // Confidence
    const confidence = parseFloat(data.confidence) || 0;
    document.getElementById('confidenceText').textContent = `${confidence.toFixed(1)}%`;
    document.getElementById('confidenceFill').style.width = `${confidence}%`;

    // Info Grid
    document.getElementById('cropType').textContent = data.crop_type || 'Unknown';
    document.getElementById('severity').textContent = data.severity || 'Unknown';
    document.getElementById('affectedArea').textContent = data.affected_area || 'Unknown';
    document.getElementById('spreadRisk').textContent = data.spread_risk || 'Unknown';
    
    // Treatment
    document.getElementById('treatmentText').textContent = data.treatment || 'No treatment information available.';

    // Additional Images (placeholder logic)
    // In a real app, you might fetch these URLs based on the disease
    const img1 = document.getElementById('additionalImage1');
    const img2 = document.getElementById('additionalImage2');
    img1.src = `/static/tomato.jpeg`; // Placeholder
    img2.src = `/static/potato.jpeg`; // Placeholder
    img1.alt = data.disease;
    img2.alt = data.disease;
}

function showError(message) {
    document.getElementById('emptyState').style.display = 'none';
    document.getElementById('resultContent').style.display = 'none';
    
    const infoDiv = document.getElementById('info');
    infoDiv.style.color = '#dc2626';
    infoDiv.style.fontWeight = '500';
    infoDiv.style.textAlign = 'center';
    info.innerHTML = `<i class="fas fa-exclamation-triangle" style="margin-right: 8px;"></i> ${message}`;
}
