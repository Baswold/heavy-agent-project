// app.js
// Frontend logic for the Heavy Multi‑Agent Chat UI. Handles user input,
// sending messages to the backend, updating the conversation display and
// managing the settings modal.

document.addEventListener('DOMContentLoaded', () => {
  const chatContainer = document.getElementById('chat-container');
  const inputField = document.getElementById('input-field');
  const sendButton = document.getElementById('send-button');
  const settingsButton = document.getElementById('settings-button');
  const modal = document.getElementById('settings-modal');
  const closeModal = document.getElementById('close-modal');
  const saveSettings = document.getElementById('save-settings');

  function autoResizeTextarea(textarea) {
    if (!textarea) return;

    textarea.style.height = 'auto';
    const newHeight = Math.min(textarea.scrollHeight, 200);
    textarea.style.height = `${newHeight}px`;
    textarea.style.overflowY = textarea.scrollHeight > 200 ? 'auto' : 'hidden';
  }

  if (inputField && inputField.tagName === 'TEXTAREA') {
    inputField.addEventListener('input', () => autoResizeTextarea(inputField));
    autoResizeTextarea(inputField);
  }

  // State
  let config = {
    provider: 'openai',
    api_keys: {
      openai: '',
      anthropic: '',
      gemini: ''
    },
    features: {
      heavy_mode: false,
      rag_mode: false,
      memory: false,
      code_execution: false,
      html_render: false,
      summarization: false,
      search: false,
      sentiment_analysis: false,
      multi_provider_consensus: false,
      voice_mode: false
    },
    n_agents: 4
  };

  // Utility to append a message to the chat
  function appendMessage(text, sender) {
    const msg = document.createElement('div');
    msg.classList.add('message', sender);
    // For HTML responses, we need to detect and embed
    if (sender === 'assistant' && text.match(/<html[\s\S]*<\/html>/i)) {
      // Extract HTML content
      const htmlMatch = text.match(/(<html[\s\S]*<\/html>)/i);
      const htmlContent = htmlMatch ? htmlMatch[1] : '';
      // Create an iframe to render the HTML
      const iframe = document.createElement('iframe');
      iframe.classList.add('assistant-html');
      iframe.style.width = '100%';
      iframe.style.height = '300px';
      iframe.srcdoc = htmlContent;
      // Remove the HTML from the text and append separately
      const cleanText = text.replace(htmlContent, '').trim();
      if (cleanText) {
        const textNode = document.createElement('div');
        textNode.textContent = cleanText;
        msg.appendChild(textNode);
      }
      msg.appendChild(iframe);
    } else {
      msg.textContent = text;
    }
    chatContainer.appendChild(msg);
    // Scroll to bottom
    chatContainer.scrollTop = chatContainer.scrollHeight;
  }

  // Send message to backend
  async function sendMessage() {
    const userMessage = inputField.value.trim();
    if (!userMessage) return;
    
    // Input validation
    if (userMessage.length > 10000) {
      appendMessage('[Error] Message too long (max 10000 characters)', 'assistant');
      return;
    }
    
    appendMessage(userMessage, 'user');
    inputField.value = '';
    autoResizeTextarea(inputField);
    sendButton.disabled = true;
    sendButton.textContent = 'Sending...';
    
    // Show loading indicator for heavy mode
    if (config.features.heavy_mode) {
      appendMessage('🔄 Multi-agent processing in progress...', 'system');
    }
    
    try {
      const response = await fetch('/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message: userMessage,
          provider: config.provider,
          api_keys: config.api_keys,
          features: config.features,
          n_agents: config.n_agents
        })
      });
      
      const data = await response.json();
      
      // Remove loading indicator if it exists
      const loadingMessages = document.querySelectorAll('.message.system');
      loadingMessages.forEach(msg => msg.remove());
      
      if (data.error) {
        appendMessage(`[Error] ${data.error}`, 'assistant');
      } else {
        appendMessage(data.response, 'assistant');
      }
    } catch (err) {
      // Remove loading indicator if it exists
      const loadingMessages = document.querySelectorAll('.message.system');
      loadingMessages.forEach(msg => msg.remove());
      appendMessage(`[Network Error] ${err.message}`, 'assistant');
    } finally {
      sendButton.disabled = false;
      sendButton.textContent = 'Send';
    }
  }

  // Settings modal handlers
  function populateSettings() {
    // Provider select
    document.getElementById('provider-select').value = config.provider;
    // API keys
    document.getElementById('openai-key').value = config.api_keys.openai;
    document.getElementById('anthropic-key').value = config.api_keys.anthropic;
    document.getElementById('gemini-key').value = config.api_keys.gemini;
    // Number of agents
    document.getElementById('n-agents').value = config.n_agents;
    // Feature toggles
    for (const key in config.features) {
      const el = document.getElementById(`feat-${key}`);
      if (el) el.checked = Boolean(config.features[key]);
    }
  }

  function readSettings() {
    config.provider = document.getElementById('provider-select').value;
    config.api_keys.openai = document.getElementById('openai-key').value.trim();
    config.api_keys.anthropic = document.getElementById('anthropic-key').value.trim();
    config.api_keys.gemini = document.getElementById('gemini-key').value.trim();
    config.n_agents = parseInt(document.getElementById('n-agents').value) || 4;
    for (const key in config.features) {
      const el = document.getElementById(`feat-${key}`);
      if (el) config.features[key] = el.checked;
    }
  }

  settingsButton.addEventListener('click', () => {
    populateSettings();
    modal.style.display = 'flex';
  });

  closeModal.addEventListener('click', () => {
    modal.style.display = 'none';
  });

  saveSettings.addEventListener('click', () => {
    readSettings();
    modal.style.display = 'none';
  });

  sendButton.addEventListener('click', () => {
    sendMessage();
  });

  inputField.addEventListener('keypress', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });
});