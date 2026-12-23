let audioContext;
let processor;
let inputNode;
let audioChunks = [];
let isRecording = false;
let streamRef;

const recordButton = document.getElementById('recordButton');
const stopButton = document.getElementById('stopButton');
const statusIndicator = document.getElementById('status');
const resultContainer = document.getElementById('resultContainer');
const predictionText = document.getElementById('prediction');
const loader = document.getElementById('loader');
const sirenAudio = document.getElementById('sirenAudio');
const exitButton = document.getElementById('exitButton');

recordButton.addEventListener('click', startRecording);
stopButton.addEventListener('click', stopRecording);
exitButton.addEventListener('click', shutdownSystem);

async function shutdownSystem() {
    exitButton.disabled = true;
    exitButton.innerHTML = '<span class="icon">⌛</span> Shutting Down...';
    try {
        await fetch('/shutdown', { method: 'POST' });
    } catch(e) {
        // Will throw an error because the server instantly dies
    }
    document.body.innerHTML = '<div class="container" style="text-align: center; color: white;"><h2>System Offline</h2><p>You can close this tab now.</p></div>';
}

async function startRecording() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        streamRef = stream;
        
        audioContext = new (window.AudioContext || window.webkitAudioContext)();
        inputNode = audioContext.createMediaStreamSource(stream);
        
        // Use ScriptProcessorNode to capture raw PCM data
        processor = audioContext.createScriptProcessor(4096, 1, 1);
        
        audioChunks = [];
        processor.onaudioprocess = (e) => {
            if (!isRecording) return;
            const channelData = e.inputBuffer.getChannelData(0);
            // Copy data to avoid losing it when buffer is reused
            audioChunks.push(new Float32Array(channelData));
        };
        
        // Connect the nodes
        inputNode.connect(processor);
        processor.connect(audioContext.destination);

        isRecording = true;
        
        // Update UI
        recordButton.disabled = true;
        stopButton.disabled = false;
        statusIndicator.textContent = 'Recording...';
        statusIndicator.className = 'status-indicator status-recording';
        resultContainer.style.display = 'none';
        sirenAudio.pause();
        sirenAudio.currentTime = 0;
        
    } catch (err) {
        console.error('Error accessing microphone:', err);
        alert('Could not access microphone. Please ensure giving permission.');
    }
}

function stopRecording() {
    if (isRecording) {
        isRecording = false;
        
        processor.disconnect();
        inputNode.disconnect();
        streamRef.getTracks().forEach(track => track.stop());
        
        // Update UI
        recordButton.disabled = false;
        stopButton.disabled = true;
        statusIndicator.textContent = 'Processing';
        statusIndicator.className = 'status-indicator';
        loader.style.display = 'flex';
        
        sendAudioToServer();
    }
}

async function sendAudioToServer() {
    // 1. Merge audio chunks
    const totalLength = audioChunks.reduce((acc, chunk) => acc + chunk.length, 0);
    const audioData = new Float32Array(totalLength);
    let offset = 0;
    for (let chunk of audioChunks) {
        audioData.set(chunk, offset);
        offset += chunk.length;
    }
    
    // 2. Encode to WAV
    const wavBlob = encodeWAV(audioData, audioContext.sampleRate);
    
    const formData = new FormData();
    formData.append('audio', wavBlob, 'recording.wav');

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();
        
        loader.style.display = 'none';
        
        if (response.ok) {
            displayResult(data.prediction);
        } else {
            console.error('Server error:', data.error);
            alert('Error analyzing audio: ' + data.error);
            statusIndicator.textContent = 'Error';
        }
    } catch (err) {
        console.error('Network error:', err);
        loader.style.display = 'none';
        alert('Failed to connect to server.');
        statusIndicator.textContent = 'Error';
    }
}

function encodeWAV(samples, sampleRate) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);

    const writeString = (view, offset, string) => {
        for (let i = 0; i < string.length; i++) {
            view.setUint8(offset + i, string.charCodeAt(i));
        }
    };

    // RIFF format header
    writeString(view, 0, 'RIFF');
    view.setUint32(4, 36 + samples.length * 2, true);
    writeString(view, 8, 'WAVE');
    
    // fmt subchunk
    writeString(view, 12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true); // PCM
    view.setUint16(22, 1, true); // mono
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    
    // data subchunk
    writeString(view, 36, 'data');
    view.setUint32(40, samples.length * 2, true);

    // write PCM samples
    let index = 44;
    for (let i = 0; i < samples.length; i++, index += 2) {
        let s = Math.max(-1, Math.min(1, samples[i]));
        s = s < 0 ? s * 0x8000 : s * 0x7FFF; // scale to 16-bit int
        view.setInt16(index, s, true);
    }

    return new Blob([buffer], { type: 'audio/wav' });
}

function displayResult(prediction) {
    statusIndicator.textContent = 'Ready';
    resultContainer.style.display = 'block';
    predictionText.textContent = prediction;
    
    // Clear previous classes
    predictionText.className = 'prediction-text';
    
    if (prediction === 'Fatigued') {
        predictionText.classList.add('prediction-fatigued');
        // Trigger Siren
        sirenAudio.play().catch(e => console.log('Audio playback blocked by browser:', e));
    } else {
        predictionText.classList.add('prediction-not-fatigued');
    }
}
