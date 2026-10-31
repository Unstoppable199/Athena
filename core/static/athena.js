  const messages = document.getElementById("messages");

  /* The welcome panel, kept as written so it can be put back when a
     conversation is cleared. Read once, before anything has had a
     chance to replace it. */
  const EMPTY_STATE_HTML = messages.innerHTML;

  /* The most recent reply from Athena, which is the only one that can
     be redone - redoing an older one would mean discarding everything
     said since. Declared here because addRow() and clearConversation()
     both touch it and neither owns it. */
  let lastAthenaRow = null;
  /* The newest question on screen, and whether the box holds an edit
     of it: sending then replaces that question and its answer. */
  let lastUserRow = null;
  let editingLast = false;

  const input = document.getElementById("input");
  const sendBtn = document.getElementById("send");
  const pendingImageEl = document.getElementById("pending-image");
  const pendingImageContainer = document.getElementById("pending-image-container");
  const removeImageBtn = document.getElementById("remove-image");
  const sessionTokensEl = document.getElementById("session-tokens");
  const soundToggle = document.getElementById("sound-toggle");

  let pendingImageBase64 = null;
  let sessionTokens = 0;
  let soundOn = localStorage.getItem("athena-sound") !== "off";

  syncSoundButton();

  function syncSoundButton() {
    soundToggle.classList.toggle("off", !soundOn);
    soundToggle.title = soundOn
      ? "Completion sound on"
      : "Completion sound off";
  }

  soundToggle.addEventListener("click", () => {
    soundOn = !soundOn;
    localStorage.setItem("athena-sound", soundOn ? "on" : "off");
    syncSoundButton();
    if (soundOn) beep();
  });

  /* ---------------------------------------------------------------
     Voice.

     Reading answers aloud uses Windows' own voices through the
     browser, offline: only voices marked as local are used, never a
     network one. Speaking a question records the microphone here,
     sends plain 16 kHz audio to /transcribe (local Whisper on this
     computer) and sends the text like a typed message.
     --------------------------------------------------------------- */

  const speakToggle = document.getElementById("speak-toggle");
  const micBtn = document.getElementById("mic");
  let speakOn = localStorage.getItem("athena-speak") === "on";

  function localVoice() {
    const voices = (window.speechSynthesis && speechSynthesis.getVoices()) || [];
    const local = voices.filter((v) => v.localService);
    for (const lang of ["en-IN", "en-GB", "en-US"]) {
      const match = local.find((v) => v.lang.replace("_", "-").toLowerCase() === lang.toLowerCase());
      if (match) return match;
    }
    return local.find((v) => /^en/i.test(v.lang)) || local[0] || null;
  }

  function syncSpeakButton() {
    speakToggle.classList.toggle("off", !speakOn);
    speakToggle.title = speakOn ? "Read answers aloud: on" : "Read answers aloud: off";
    speakToggle.setAttribute("aria-pressed", String(speakOn));
  }

  function stopSpeaking() {
    if (window.speechSynthesis) speechSynthesis.cancel();
  }

  function speak(text) {
    if (!speakOn || !window.speechSynthesis || !text) return;
    const voice = localVoice();
    if (!voice) return;   /* no offline voice: stay silent rather than use a network one */
    stopSpeaking();
    const utterance = new SpeechSynthesisUtterance(text.slice(0, 4000));
    utterance.voice = voice;
    utterance.lang = voice.lang;
    speechSynthesis.speak(utterance);
  }

  if (!window.speechSynthesis) {
    speakToggle.hidden = true;
  } else {
    syncSpeakButton();
    speakToggle.addEventListener("click", () => {
      speakOn = !speakOn;
      localStorage.setItem("athena-speak", speakOn ? "on" : "off");
      syncSpeakButton();
      if (!speakOn) stopSpeaking();
    });
  }

  let recorder = null;

  async function startRecording() {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } });
    const context = new AudioContext();
    const source = context.createMediaStreamSource(stream);
    const processor = context.createScriptProcessor(4096, 1, 1);
    const chunks = [];
    processor.onaudioprocess = (e) => chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
    source.connect(processor);
    processor.connect(context.destination);
    recorder = { stream, context, source, processor, chunks, rate: context.sampleRate };
  }

  /* Down to 16 kHz mono 16-bit, the form Whisper wants, as base64. */
  function encodeRecording(rec) {
    const total = rec.chunks.reduce((n, c) => n + c.length, 0);
    const input = new Float32Array(total);
    let offset = 0;
    for (const c of rec.chunks) { input.set(c, offset); offset += c.length; }
    const ratio = rec.rate / 16000;
    const length = Math.floor(input.length / ratio);
    const pcm = new Int16Array(length);
    for (let i = 0; i < length; i++) {
      const start = Math.floor(i * ratio), end = Math.min(input.length, Math.floor((i + 1) * ratio));
      let sum = 0;
      for (let j = start; j < end; j++) sum += input[j];
      const v = Math.max(-1, Math.min(1, sum / Math.max(1, end - start)));
      pcm[i] = v < 0 ? v * 0x8000 : v * 0x7fff;
    }
    const bytes = new Uint8Array(pcm.buffer);
    let binary = "";
    for (let i = 0; i < bytes.length; i += 0x8000) binary += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
    return btoa(binary);
  }

  async function stopRecording() {
    const rec = recorder;
    recorder = null;
    rec.processor.disconnect();
    rec.source.disconnect();
    rec.stream.getTracks().forEach((t) => t.stop());
    await rec.context.close();
    return encodeRecording(rec);
  }

  function setMic(state) {
    micBtn.classList.toggle("recording", state === "recording");
    micBtn.classList.toggle("working", state === "working");
    micBtn.title = state === "recording" ? "Stop recording"
      : state === "working" ? "Working out what you said..." : "Speak your message";
    micBtn.setAttribute("aria-label", micBtn.title);
  }

  micBtn.addEventListener("click", async () => {
    if (micBtn.classList.contains("working")) return;
    if (!recorder) {
      if (answering || switchingMode) return;
      stopSpeaking();
      try {
        await startRecording();
        setMic("recording");
      } catch (err) {
        alert("Athena couldn't use the microphone. Allow microphone access for this page and try again.");
      }
      return;
    }
    setMic("working");
    try {
      const audio = await stopRecording();
      const res = await fetch("/transcribe", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ audio }),
      });
      const data = await res.json();
      if (!data.ok) {
        alert(data.error || "Couldn't make out the recording.");
      } else if (data.text) {
        /* Shown for checking, not sent: fix any misheard word, then
           press Enter. */
        input.value = data.text;
        input.focus();
        input.setSelectionRange(input.value.length, input.value.length);
        input.dispatchEvent(new Event("input"));
      }
    } catch (err) {
      alert("Couldn't reach Athena to transcribe the recording.");
    } finally {
      setMic("idle");
    }
  });

  fetch("/voice").then((r) => r.json()).then((d) => {
    micBtn.hidden = !(d.available && navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
  }).catch(() => { micBtn.hidden = true; });

  /* ---------------------------------------------------------------
     Mode picker.

     Switching modes swaps the loaded model, which takes time - only
     one model fits in the graphics card at once, so the outgoing one
     is unloaded before the new one loads. The picker is disabled and
     the status pill says what is happening, otherwise the first
     message afterwards just looks slow for no visible reason.
     --------------------------------------------------------------- */

  const modeButton = document.getElementById("mode-button");
  const modeMenu = document.getElementById("mode-menu");
  const modeCurrent = document.getElementById("mode-current");

  /* The modes as /modes described them: name, label, blurb, model. */
  let modes = [];
  let currentMode = localStorage.getItem("athena-mode") || "";

  /* Short or detailed answers, for modes that offer the choice (Ultra,
     where every written token costs seconds). Short unless the user
     picked detailed; kept in the browser like the mode. */
  let detailedAnswers = localStorage.getItem("athena-detailed") === "on";

  /* True only while a model is being swapped. Checked in send() as
     well as disabling the button, because Enter reaches send()
     directly and would otherwise sail past a disabled button. */
  let switchingMode = false;

  /* True from the moment a message is sent until its reply lands.
     While it is set the send button becomes a stop button and the mode
     picker is locked - switching mode unloads the model that is
     halfway through answering.

     Declared up here, not down with send(), because applyMode() reads
     it and runs first: loadModes() calls it during startup, which is
     before a declaration further down the file has been reached. */
  let answering = false;

  /* Lets the browser give up waiting. The server is told separately,
     through /stop: this only ends the wait on this side, and without
     it the page would sit on a request whose answer is being thrown
     away anyway. */
  let inFlight = null;

  async function loadModes() {
    try {
      const res = await fetch("/modes");
      const data = await res.json();

      modes = data.modes;

      /* The server is the authority on what is actually loaded. A
         stored choice is only applied if it differs, so a stale value
         in the browser cannot silently disagree with the model that
         is really running.

         A stored name that is no longer in the list is still sent:
         the server follows renames, so a browser holding "study" from
         before it became Max gets Max, rather than quietly falling
         back to the default with no sign the choice was dropped.
         applyMode() overwrites currentMode from the reply either
         way. */
      if (currentMode && currentMode !== data.current) {
        await applyMode(currentMode);
      } else {
        currentMode = data.current;
      }

      /* Same rule as the mode: the server holds what is in effect. */
      if (detailedAnswers !== Boolean(data.detailed)) {
        await applyAnswerLength(detailedAnswers);
      }

      renderModes();

    } catch (err) {
      modeButton.parentElement.style.display = "none";
    }
  }

  /* The button shows the current mode; the menu lists every mode with
     what it is for and which model answers, the current one marked. */
  function renderModes() {
    const current = modes.find((m) => m.name === currentMode);
    modeCurrent.textContent = current ? current.label : currentMode;

    modeMenu.innerHTML = "";

    for (const mode of modes) {
      const option = document.createElement("button");
      option.type = "button";
      option.className = "mode-option";
      option.setAttribute("role", "option");
      option.setAttribute("aria-selected", String(mode.name === currentMode));
      option.dataset.mode = mode.name;

      const name = document.createElement("span");
      name.className = "mode-name";
      name.textContent = mode.label;

      const model = document.createElement("span");
      model.className = "mode-model";
      model.textContent = mode.model;

      const blurb = document.createElement("span");
      blurb.className = "mode-blurb";
      blurb.textContent = mode.blurb;

      option.append(name, model, blurb);
      option.addEventListener("click", () => {
        showModeMenu(false);
        modeButton.focus();
        if (mode.name !== currentMode) applyMode(mode.name, true);
      });

      modeMenu.appendChild(option);

      /* Below a mode that offers it: short or detailed answers. A row
         of its own, not inside the option, since a button can't hold
         buttons. Choosing doesn't switch mode or close the menu. */
      if (mode.lengths) {
        const row = document.createElement("div");
        row.className = "mode-length";
        row.setAttribute("role", "group");
        row.setAttribute("aria-label", mode.label + " answer length");

        const label = document.createElement("span");
        label.textContent = "Answers";
        row.appendChild(label);

        for (const [detailed, text, title] of [
          [false, "Short", "A few sentences. Much quicker."],
          [true, "Detailed", "A full explanation with the working. Takes longer."],
        ]) {
          const choice = document.createElement("button");
          choice.type = "button";
          choice.textContent = text;
          choice.title = title;
          choice.setAttribute("aria-pressed", String(detailedAnswers === detailed));
          choice.addEventListener("click", (e) => {
            e.stopPropagation();
            if (detailedAnswers !== detailed) applyAnswerLength(detailed).then(renderModes);
          });
          row.appendChild(choice);
        }

        modeMenu.appendChild(row);
      }
    }
  }

  async function applyAnswerLength(detailed) {
    try {
      const res = await fetch("/answer-length", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ detailed }),
      });
      const data = await res.json();
      detailedAnswers = Boolean(data.detailed);
      localStorage.setItem("athena-detailed", detailedAnswers ? "on" : "off");
      if (!data.ok) alert(data.error || "Couldn't change the answer length.");
    } catch (err) {
      alert("Couldn't reach Athena to change the answer length.");
    }
  }

  function showModeMenu(open) {
    modeMenu.hidden = !open;
    modeButton.setAttribute("aria-expanded", String(open));

    if (open) {
      const selected = modeMenu.querySelector('[aria-selected="true"]')
        || modeMenu.firstElementChild;
      if (selected) selected.focus();
    }
  }

  modeButton.addEventListener("click", () => showModeMenu(modeMenu.hidden));

  /* Arrow keys move through the modes, Escape closes without changing. */
  modeMenu.addEventListener("keydown", (e) => {
    const options = Array.from(modeMenu.querySelectorAll(".mode-option"));
    const index = options.indexOf(document.activeElement);

    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      const step = e.key === "ArrowDown" ? 1 : -1;
      options[(index + step + options.length) % options.length].focus();
    } else if (e.key === "Escape") {
      e.stopPropagation();
      showModeMenu(false);
      modeButton.focus();
    }
  });

  document.addEventListener("click", (e) => {
    if (modeMenu.hidden) return;
    if (modeMenu.contains(e.target) || modeButton.contains(e.target)) return;
    showModeMenu(false);
  });

  /* `announce` is set only for a switch the user made in the picker,
     not for restoring the saved mode when the page loads. */
  async function applyMode(name, announce) {
    /* Refused outright while a reply is running. Switching unloads the
       model that is halfway through answering, so the running turn
       would fail on its next call. The picker is disabled during a
       reply, but this is reached from loadModes() on startup too. */
    if (answering) return;

    /* Nothing may be sent while a model is loading. The outgoing model
       is unloaded before the new one loads, so for those seconds there
       is nothing to answer with - a message sent now would either fail
       or be answered by whichever model happened to win the race. */
    switchingMode = true;
    modeButton.disabled = true;
    sendBtn.disabled = true;
    input.disabled = true;
    /* The placeholder in the box says "Loading model..." on its own,
       so there is no second label for it in the header. */
    input.placeholder = "Loading model...";

    try {
      const res = await fetch("/mode", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: name }),
      });

      const data = await res.json();

      if (data.ok) {
        const switchedToUltra = data.mode === "ultra" && currentMode !== "ultra";
        currentMode = data.mode;
        localStorage.setItem("athena-mode", currentMode);
        if (announce && switchedToUltra) showUltraNotice();
      } else {
        currentMode = data.mode;
        alert(data.error || "That mode couldn't be loaded.");
      }

    } catch (err) {
      alert("Couldn't reach Athena to change mode.");

    } finally {
      switchingMode = false;
      renderModes();
      /* Not unconditionally re-enabled: a reply could have started in
         the meantime, and the picker has to stay locked for it. */
      modeButton.disabled = answering;
      sendBtn.disabled = false;
      input.disabled = false;
      input.placeholder = "Talk to Athena...";
    }
  }

  /* Awaited before the conversation is reopened (see the end of this
     file). Run side by side, a mode switch at startup held the server
     while the reopen ran, and the window came up empty while the server
     still had the old conversation loaded - so the next answer used
     context the user couldn't see. */
  const modesReady = loadModes();


  /* ---------------------------------------------------------------
     Focus: what the messages are about (core/focus.py).

     Picked from the button left of the mode, it stays until changed,
     like the mode. Typed as a slash command at the start of a message
     ("/web who won"), it applies to that message only; typing "/"
     offers the commands.
     --------------------------------------------------------------- */

  const focusButton = document.getElementById("focus-button");
  const focusMenu = document.getElementById("focus-menu");
  const focusCurrent = document.getElementById("focus-current");
  const slashMenu = document.getElementById("slash-menu");

  let focuses = [];
  let currentFocus = localStorage.getItem("athena-focus") || "general";

  /* Folders Files and Find search. Empty means the usual ones. */
  let folderDefaults = [];
  let chosenFolders = [];
  try { chosenFolders = JSON.parse(localStorage.getItem("athena-folders") || "[]"); } catch (err) { chosenFolders = []; }

  async function loadFocuses() {
    try {
      const res = await fetch("/focuses");
      const data = await res.json();
      focuses = data.focuses || [];

      /* Same rule as the mode: applied only if the server differs. */
      if (currentFocus !== data.current && focuses.some((f) => f.name === currentFocus)) {
        await applyFocus(currentFocus);
      } else {
        currentFocus = data.current;
      }

      try {
        const folders = await (await fetch("/search-folders")).json();
        folderDefaults = folders.defaults || [];
        const server = folders.selected || [];
        if (JSON.stringify(server) !== JSON.stringify(chosenFolders)) {
          await applyFolders(chosenFolders, true);
        }
      } catch (err) { /* the folder row just isn't shown */ }

      renderFocuses();
    } catch (err) {
      focusButton.parentElement.style.display = "none";
    }
  }

  function focusOption(item, selected) {
    const option = document.createElement("button");
    option.type = "button";
    option.className = "mode-option";
    option.setAttribute("role", "option");
    option.setAttribute("aria-selected", String(selected));
    option.dataset.focus = item.name;

    const name = document.createElement("span");
    name.className = "mode-name";
    name.textContent = item.label;

    const command = document.createElement("span");
    command.className = "mode-model";
    command.textContent = item.command ? "/" + item.command : "";

    const blurb = document.createElement("span");
    blurb.className = "mode-blurb";
    blurb.textContent = item.blurb;

    option.append(name, command, blurb);
    return option;
  }

  function renderFocuses() {
    const current = focuses.find((f) => f.name === currentFocus);
    focusCurrent.textContent = current ? current.label : "General";
    focusButton.classList.toggle("narrowed", currentFocus !== "general");

    focusMenu.innerHTML = "";
    for (const item of focuses) {
      const option = focusOption(item, item.name === currentFocus);
      option.addEventListener("click", () => {
        showFocusMenu(false);
        focusButton.focus();
        if (item.name !== currentFocus) applyFocus(item.name).then(renderFocuses);
      });
      focusMenu.appendChild(option);
      if (item.name === "files" || item.name === "find") focusMenu.appendChild(folderRow(item));
    }
  }

  /* "Search in": the usual folders and any added, as on/off buttons.
     None on means all the usual ones. Shown under Files and under Find;
     it is one setting for both. */
  function folderRow(item) {
    const row = document.createElement("div");
    row.className = "mode-length folder-row";
    row.setAttribute("role", "group");
    row.setAttribute("aria-label", item.label + ": folders to search");

    const label = document.createElement("span");
    label.textContent = "Search in";
    row.appendChild(label);

    const chip = (text, title, pressed, onClick) => {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = text;
      b.title = title;
      b.setAttribute("aria-pressed", String(pressed));
      b.addEventListener("click", (e) => { e.stopPropagation(); onClick(); });
      row.appendChild(b);
    };

    chip("All", "Documents, Desktop, Downloads, Pictures and OneDrive", !chosenFolders.length,
         () => applyFolders([]).then(renderFocuses));

    const known = folderDefaults.map((f) => f.path);
    const shown = folderDefaults.concat(
      chosenFolders.filter((p) => !known.includes(p)).map((p) => ({ label: p.split(/[\\/]/).pop() || p, path: p })));

    for (const folder of shown) {
      const on = chosenFolders.includes(folder.path);
      chip(folder.label, folder.path, on, () => {
        const next = on ? chosenFolders.filter((p) => p !== folder.path) : chosenFolders.concat([folder.path]);
        applyFolders(next).then(renderFocuses);
      });
    }

    chip("+ Folder", "Add another folder to search", false, () => openFolderPicker(row));

    return row;
  }

  /* "+ Folder": a box that suggests folders as you type - a folder's
     name ("college"), or a path to complete ("C:\Users\me\Co"). Enter
     or a click adds it. */
  function openFolderPicker(row) {
    if (row.querySelector(".folder-picker")) return;

    const picker = document.createElement("div");
    picker.className = "folder-picker";
    const box = document.createElement("input");
    box.type = "text";
    box.placeholder = "Folder name or path";
    box.setAttribute("aria-label", "Folder to add");
    const list = document.createElement("div");
    list.className = "folder-suggestions";
    list.setAttribute("role", "listbox");
    picker.append(box, list);
    row.appendChild(picker);

    let timer = null;
    let shown = [];
    let active = -1;

    const add = (path) => {
      if (path && path.trim()) applyFolders(chosenFolders.concat([path.trim()])).then(renderFocuses);
    };

    const render = () => {
      list.innerHTML = "";
      shown.forEach((path, i) => {
        const option = document.createElement("button");
        option.type = "button";
        option.textContent = path;
        option.setAttribute("role", "option");
        option.setAttribute("aria-selected", String(i === active));
        option.addEventListener("mousedown", (e) => { e.preventDefault(); add(path); });
        list.appendChild(option);
      });
    };

    const suggest = async () => {
      try {
        const res = await fetch("/search-folders/suggest?q=" + encodeURIComponent(box.value));
        shown = (await res.json()).folders || [];
      } catch (err) {
        shown = [];
      }
      active = -1;
      render();
    };

    box.addEventListener("input", () => {
      clearTimeout(timer);
      timer = setTimeout(suggest, 150);
    });
    box.addEventListener("click", (e) => e.stopPropagation());
    box.addEventListener("keydown", (e) => {
      e.stopPropagation();
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault();
        if (!shown.length) return;
        active = (active + (e.key === "ArrowDown" ? 1 : -1) + shown.length) % shown.length;
        render();
      } else if (e.key === "Enter") {
        e.preventDefault();
        add(active >= 0 ? shown[active] : box.value);
      } else if (e.key === "Escape") {
        picker.remove();
      }
    });

    box.focus();
    suggest();
  }

  async function applyFolders(folders, quiet) {
    try {
      const res = await fetch("/search-folders", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ folders }),
      });
      const data = await res.json();
      chosenFolders = data.selected || [];
      localStorage.setItem("athena-folders", JSON.stringify(chosenFolders));
      if (!data.ok && !quiet) alert(data.error || "Couldn't change the folders.");
    } catch (err) {
      if (!quiet) alert("Couldn't reach Athena to change the folders.");
    }
  }

  async function applyFocus(name) {
    try {
      const res = await fetch("/focus", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ focus: name }),
      });
      const data = await res.json();
      currentFocus = data.focus || "general";
      localStorage.setItem("athena-focus", currentFocus);
      if (!data.ok) alert(data.error || "Couldn't change the focus.");
    } catch (err) {
      alert("Couldn't reach Athena to change the focus.");
    }
  }

  function showFocusMenu(open) {
    focusMenu.hidden = !open;
    focusButton.setAttribute("aria-expanded", String(open));
    if (open) {
      showModeMenu(false);
      const selected = focusMenu.querySelector('[aria-selected="true"]') || focusMenu.firstElementChild;
      if (selected) selected.focus();
    }
  }

  focusButton.addEventListener("click", () => showFocusMenu(focusMenu.hidden));

  focusMenu.addEventListener("keydown", (e) => {
    const options = Array.from(focusMenu.querySelectorAll(".mode-option"));
    const index = options.indexOf(document.activeElement);
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      const step = e.key === "ArrowDown" ? 1 : -1;
      options[(index + step + options.length) % options.length].focus();
    } else if (e.key === "Escape") {
      e.stopPropagation();
      showFocusMenu(false);
      focusButton.focus();
    }
  });

  document.addEventListener("click", (e) => {
    if (!focusMenu.hidden && !focusMenu.contains(e.target) && !focusButton.contains(e.target)) {
      showFocusMenu(false);
    }
    if (!slashMenu.hidden && !slashMenu.contains(e.target) && e.target !== input) {
      showSlashMenu([]);
    }
  });

  /* Slash commands: shown while the message is just "/" and letters. */
  let slashChoices = [];
  let slashIndex = 0;

  function showSlashMenu(choices) {
    slashChoices = choices;
    slashIndex = 0;
    slashMenu.innerHTML = "";
    slashMenu.hidden = !choices.length;
    choices.forEach((item, i) => {
      const option = focusOption(item, i === slashIndex);
      option.tabIndex = -1;
      option.addEventListener("mousedown", (e) => {
        e.preventDefault();
        completeSlash(item);
      });
      slashMenu.appendChild(option);
    });
  }

  function completeSlash(item) {
    input.value = "/" + item.command + " ";
    showSlashMenu([]);
    input.focus();
  }

  function updateSlashMenu() {
    const typed = input.value.match(/^\/([a-z]*)$/i);
    if (!typed) {
      if (!slashMenu.hidden) showSlashMenu([]);
      return;
    }
    const prefix = typed[1].toLowerCase();
    showSlashMenu(focuses.filter((f) => f.command && f.command.startsWith(prefix)));
  }

  input.addEventListener("input", updateSlashMenu);

  /* Registered before the send handler below, so a highlighted command
     is completed rather than sent. */
  input.addEventListener("keydown", (e) => {
    if (slashMenu.hidden || !slashChoices.length) return;
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      slashIndex = (slashIndex + (e.key === "ArrowDown" ? 1 : -1) + slashChoices.length) % slashChoices.length;
      slashMenu.querySelectorAll(".mode-option").forEach((o, i) =>
        o.setAttribute("aria-selected", String(i === slashIndex)));
    } else if (e.key === "Enter" || e.key === "Tab") {
      e.preventDefault();
      e.stopImmediatePropagation();
      completeSlash(slashChoices[slashIndex]);
    } else if (e.key === "Escape") {
      e.stopImmediatePropagation();
      showSlashMenu([]);
    }
  });

  loadFocuses();


  /* Export: Markdown from the server, or the browser's print dialog,
     which offers "Save as PDF". */
  const exportToggle = document.getElementById("export-toggle");
  const exportMenu = document.getElementById("export-menu");

  function showExportMenu(open) {
    exportMenu.hidden = !open;
    exportToggle.setAttribute("aria-expanded", String(open));
    if (open) exportMenu.querySelector("button").focus();
  }

  exportToggle.addEventListener("click", (e) => {
    e.stopPropagation();
    showExportMenu(exportMenu.hidden);
  });

  exportMenu.addEventListener("click", (e) => {
    const choice = e.target.closest("[data-export]");
    if (!choice) return;
    showExportMenu(false);
    if (choice.dataset.export === "md") {
      const link = document.createElement("a");
      link.href = "/conversation/export";
      link.download = "";
      document.body.appendChild(link);
      link.click();
      link.remove();
    } else {
      window.print();
    }
  });

  exportMenu.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      showExportMenu(false);
      exportToggle.focus();
    }
  });

  document.addEventListener("click", (e) => {
    if (!exportMenu.hidden && !exportMenu.contains(e.target)) showExportMenu(false);
  });


  /* ---------------------------------------------------------------
     Saved conversations.

     Conversations used to live only in memory, so closing Athena threw
     them away. They are now written to disk after every turn, and this
     is the way back to them.
     --------------------------------------------------------------- */

  const historyPanel = document.getElementById("history-panel");
  const historyList = document.getElementById("history-list");
  const historyToggle = document.getElementById("history-toggle");
  const newChatBtn = document.getElementById("new-chat");

  function whenText(seconds) {
    if (!seconds) return "";

    const then = new Date(seconds * 1000);
    const mins = Math.floor((Date.now() - then.getTime()) / 60000);

    if (mins < 1) return "just now";
    if (mins < 60) return mins + (mins === 1 ? " minute ago" : " minutes ago");

    const hours = Math.floor(mins / 60);
    if (hours < 24) return hours + (hours === 1 ? " hour ago" : " hours ago");

    const days = Math.floor(hours / 24);
    if (days < 7) return days + (days === 1 ? " day ago" : " days ago");

    return then.toLocaleDateString();
  }

  async function loadHistory() {
    try {
      const res = await fetch("/conversations");
      const data = await res.json();

      historyList.innerHTML = "";

      if (!data.conversations.length) {
        const empty = document.createElement("div");
        empty.className = "history-empty";
        empty.textContent =
          "No saved conversations yet. They appear here as you talk.";
        historyList.appendChild(empty);
        return;
      }

      for (const convo of data.conversations) {

        /* One waiting on its undo timer is still on the server, so it
           comes back in this list. Leaving it out keeps the list
           agreeing with what the undo bar says has happened. */
        if (pendingDelete && pendingDelete.id === convo.id) continue;

        const item = document.createElement("div");
        item.className = "history-item"
          + (convo.id === data.current ? " current" : "");

        const who = document.createElement("div");
        who.className = "who";

        const title = document.createElement("span");
        title.className = "title";
        /* textContent, not innerHTML: the title is the user's own
           first message and could contain anything. */
        title.textContent = convo.title;

        /* Exchanges, not messages. Every turn stores two - yours and
           the reply - so a three-turn conversation reporting "6
           messages" reads as twice as much as it was. */
        const turns = Math.max(1, Math.round(convo.messages / 2));

        const when = document.createElement("span");
        when.className = "when";
        when.textContent =
          whenText(convo.updated_at)
          + "  ·  " + turns + (turns === 1 ? " exchange" : " exchanges");

        who.appendChild(title);
        who.appendChild(when);
        item.appendChild(who);

        const rename = document.createElement("button");
        rename.className = "rename";
        rename.title = "Rename this conversation";
        rename.setAttribute("aria-label", "Rename this conversation");
        rename.innerHTML =
          '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 20h4l10-10-4-4L4 16v4z' +
          'M13.5 6.5l4 4" fill="none" stroke="currentColor" stroke-width="2" ' +
          'stroke-linecap="round" stroke-linejoin="round"/></svg>';
        rename.addEventListener("click", (e) => {
          e.stopPropagation();
          startRename(convo, title);
        });

        item.appendChild(rename);

        const remove = document.createElement("button");
        remove.className = "remove";
        remove.title = "Delete this conversation";
        remove.textContent = "×";
        remove.addEventListener("click", (e) => {
          /* Or clicking delete would also open the conversation on
             its way past. */
          e.stopPropagation();
          /* The row is passed so undo can simply show it again -
             nothing has been sent, so there is nothing to restore. */
          deleteConversation(convo.id, convo.title, item);
        });

        item.appendChild(remove);
        item.addEventListener("click", () => openConversation(convo.id));
        historyList.appendChild(item);
      }

    } catch (err) {
      historyList.innerHTML =
        '<div class="history-empty">Couldn\'t load saved conversations.</div>';
    }
  }

  /* Renaming happens in place: the title becomes a text box. Enter or
     clicking away saves, Escape puts the old title back. */
  function startRename(convo, titleEl) {
    const input = document.createElement("input");
    input.type = "text";
    input.className = "title-input";
    input.value = convo.title;
    input.maxLength = 60;
    input.setAttribute("aria-label", "New conversation title");

    let finished = false;

    async function finish(save) {
      if (finished) return;
      finished = true;

      const wanted = input.value.trim();
      input.replaceWith(titleEl);

      if (!save || !wanted || wanted === convo.title) return;

      try {
        const res = await fetch(
          "/conversations/" + encodeURIComponent(convo.id) + "/title",
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ title: wanted }),
          },
        );
        const data = await res.json();

        if (data.ok) {
          convo.title = data.title;
          titleEl.textContent = data.title;
        } else {
          alert(data.error || "That conversation couldn't be renamed.");
        }
      } catch (err) {
        alert("Couldn't reach Athena to rename the conversation.");
      }
    }

    /* The row opens the conversation when clicked; typing in the box
       must not. */
    input.addEventListener("click", (e) => e.stopPropagation());
    input.addEventListener("keydown", (e) => {
      e.stopPropagation();
      if (e.key === "Enter") finish(true);
      else if (e.key === "Escape") finish(false);
    });
    input.addEventListener("blur", () => finish(true));

    titleEl.replaceWith(input);
    input.focus();
    input.select();
  }

  /* Wipes the window back to an empty conversation. Used both when
     starting a new one and before drawing a loaded one, so the two
     cannot drift apart. */
  function clearConversation() {
    messages.innerHTML = "";
    minimapBlocks.innerHTML = "";
    minimapPairs.length = 0;
    rail.classList.remove("on");
    lastAthenaRow = null;
    sessionTokens = 0;
    sessionTokensEl.textContent = "0";
    resetFlow();
    /* Not left in the "working" view from the previous conversation. */
    setFlowMode("idle");
  }

  /* The suggestion buttons need no rewiring - they are handled by a
     click listener on the document, so a fresh copy works the moment
     it is in the page. */
  function showEmptyState() {
    messages.innerHTML = EMPTY_STATE_HTML;
  }

  async function openConversation(id) {
    if (answering || switchingMode) return;

    try {
      const res = await fetch("/conversations/" + encodeURIComponent(id), {
        method: "POST",
      });
      const data = await res.json();

      if (!data.ok) {
        alert(data.error || "That conversation couldn't be opened.");
        loadHistory();
        return;
      }

      clearConversation();

      for (const msg of data.messages) {
        addRow(msg.content, msg.role === "user" ? "user" : "athena");
      }

      if (!data.messages.length) showEmptyState();

      showHistory(false);
      scrollToBottom();

    } catch (err) {
      alert("Couldn't reach Athena to open that conversation.");
    }
  }

  async function newChat() {
    if (answering || switchingMode) return;

    try {
      const res = await fetch("/conversations/new", { method: "POST" });
      const data = await res.json();

      if (!data.ok) {
        alert(data.error || "Couldn't start a new conversation.");
        return;
      }

      clearConversation();
      showEmptyState();
      showHistory(false);
      input.focus();

    } catch (err) {
      alert("Couldn't reach Athena to start a new conversation.");
    }
  }

  /* Deleting a conversation.

     Nothing is asked and nothing is sent for a few seconds. The row
     disappears immediately, a bar drains at the bottom of the window,
     and the request only goes out when it empties.

     Holding the deletion rather than undoing it afterwards is what
     makes undo honest: there is nothing to restore, because nothing
     was destroyed. It also means the server needs no way to bring a
     conversation back, which would be a new thing to get wrong.

     A confirmation box did the same job by making every delete cost
     two clicks, including the ones you meant. This costs one, and
     forgives the one you didn't. */

  const UNDO_SECONDS = 6;

  const toast = document.getElementById("toast");
  const toastText = document.getElementById("toast-text");
  const toastUndo = document.getElementById("toast-undo");
  const toastTimer = document.getElementById("toast-timer");

  /* Closes a notice when its bar runs out. Deletions close themselves
     through their own commit timer instead. */
  let noticeTimer = null;

  /* Also used for notices, which pass their own button label and
     duration and need their text to wrap onto more than one line. */
  function showToast(text, onUndo, options) {
    options = options || {};
    const seconds = options.seconds || UNDO_SECONDS;

    /* Whatever replaces a notice must not be closed by its timer. */
    clearTimeout(noticeTimer);

    toastText.textContent = text;
    toastUndo.textContent = options.label || "Undo";
    toast.classList.toggle("notice", Boolean(options.notice));
    toast.hidden = false;

    /* Restarted from the beginning each time. Without clearing it the
       animation carries on from wherever the last one had got to, so a
       second delete would show a bar that was already half gone. */
    toastTimer.style.animation = "none";
    void toastTimer.offsetWidth;   // forces the style to be applied
    toastTimer.style.animation = `drain ${seconds}s linear forwards`;

    toastUndo.onclick = onUndo;
  }

  function hideToast() {
    toast.hidden = true;
    toastTimer.style.animation = "none";
    toastUndo.onclick = null;
    clearTimeout(noticeTimer);
  }

  /* Switching to Ultra deserves a word of warning, but not a dialog to
     dismiss: it is shown the way a deletion is, drains, and goes. The
     button opens the limits, which is the thing to do about it. */
  const ULTRA_NOTICE_SECONDS = 14;

  function showUltraNotice() {
    /* A deletion still counting down is committed first, so its own
       timer cannot later close this notice part-way through. */
    commitPendingDelete();

    showToast(
      "Ultra writes with a 235-billion-parameter model streamed from your " +
      "SSD. Answers can take an hour or more and use most of your GPU, CPU " +
      "and RAM. To keep using your PC meanwhile, set caps in Limits.",
      () => { hideToast(); showLimits(true); },
      { label: "Limits", seconds: ULTRA_NOTICE_SECONDS, notice: true },
    );

    noticeTimer = setTimeout(hideToast, ULTRA_NOTICE_SECONDS * 1000);
  }

  /* At most one at a time. Starting a second delete commits the
     first - simpler than a queue, and by then the first has visibly
     been on screen with its own timer. */
  let pendingDelete = null;

  function commitPendingDelete() {
    if (!pendingDelete) return;

    const { id, timer } = pendingDelete;
    clearTimeout(timer);
    pendingDelete = null;
    hideToast();

    fetch("/conversations/" + encodeURIComponent(id), { method: "DELETE" })
      .then((r) => r.json())
      .then((result) => {
        /* Refused while a reply runs: the conversation is still there,
           and the list is redrawn below to show it again. */
        if (!result.ok) {
          alert("That conversation couldn't be deleted right now. Try again once Athena has finished replying.");
        }
        return fetch("/conversations");
      })
      .then((r) => r.json())
      .then((data) => {
        /* Deleting the open conversation leaves the server on a fresh
           one, so the window has to follow it. */
        if (!data.current) {
          clearConversation();
          showEmptyState();
        }
        if (!historyPanel.hidden) loadHistory();
      })
      .catch(() => {
        /* The conversation is still there, so put the row back rather
           than leaving the list claiming otherwise. */
        if (!historyPanel.hidden) loadHistory();
      });
  }

  function undoPendingDelete() {
    if (!pendingDelete) return;

    clearTimeout(pendingDelete.timer);

    const row = pendingDelete.row;

    pendingDelete = null;
    hideToast();

    /* Nothing was sent, so this is only a matter of showing the row
       again - unless the list was rebuilt in the meantime, in which
       case that row is no longer part of the page and the list has to
       be redrawn to include the conversation again. */
    if (row && row.isConnected) {
      row.hidden = false;
    } else if (!historyPanel.hidden) {
      loadHistory();
    }
  }

  function deleteConversation(id, title, row) {
    commitPendingDelete();

    if (row) row.hidden = true;

    pendingDelete = {
      id: id,
      row: row,
      timer: setTimeout(commitPendingDelete, UNDO_SECONDS * 1000),
    };

    showToast('Deleted "' + title + '"', undoPendingDelete);
  }

  /* Closing the page commits whatever was waiting. The alternative is
     a conversation that looks deleted, is not, and comes back on the
     next load.

     keepalive lets the request outlive the page; sendBeacon cannot be
     used here because it only ever sends a POST. */
  window.addEventListener("beforeunload", () => {
    if (!pendingDelete) return;

    fetch("/conversations/" + encodeURIComponent(pendingDelete.id), {
      method: "DELETE",
      keepalive: true,
    }).catch(() => {});
  });

  /* One place that opens and closes the panel, so the button's lit
     state cannot drift out of step with whether it is showing. */
  function showHistory(open) {
    historyPanel.hidden = !open;
    historyToggle.classList.toggle("open", open);
    if (open) {
      /* One drop-down at a time; they open in the same place. */
      if (!limitsPanel.hidden) showLimits(false);
      loadHistory();
    }
  }

  historyToggle.addEventListener("click", () => showHistory(historyPanel.hidden));

  document.getElementById("history-close")
    .addEventListener("click", () => showHistory(false));

  newChatBtn.addEventListener("click", newChat);

  /* Clicking away closes the panel, which is what people expect of
     anything that drops down over the page. */
  document.addEventListener("click", (e) => {
    if (historyPanel.hidden) return;
    if (historyPanel.contains(e.target) || historyToggle.contains(e.target)) return;
    /* The undo bar is outside the panel; clicking Undo closed it. */
    if (toast.contains(e.target)) return;
    showHistory(false);
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !historyPanel.hidden) showHistory(false);
  });

  /* ---------------------------------------------------------------
     Resource limits.

     Each limit is a slider whose range comes from what the server
     detected on this machine. The top of the slider is all of it, and
     is saved as that amount: 8 GB, 16 threads, 15.3 GB.
     --------------------------------------------------------------- */

  const limitsPanel = document.getElementById("limits-panel");
  const limitsToggle = document.getElementById("limits-toggle");
  const limitsStatus = document.getElementById("limits-status");
  const limitsNotes = document.getElementById("limits-notes");
  const limitRows = Array.from(limitsPanel.querySelectorAll(".limit-row"));
  const lowPriorityBox = document.getElementById("limit-low-priority");

  /* The most each slider may reach, per limit, from the hardware. */
  function limitCeilings(hw) {
    return {
      vram_gb: hw.vram_gb,
      cpu_threads: hw.cpu_threads,
      cpu_cores: hw.cpu_threads,
      ram_gb: hw.ram_gb,
    };
  }

  /* What a slider is set to: at the top, all this machine has (8 GB,
     not the 8.5 step a half-gigabyte slider might stop at). */
  function sliderValue(row) {
    const range = row.querySelector(".limit-range");
    if (!range.max) return null;
    return isCapped(row) ? Number(range.value) : Number(row.dataset.ceiling);
  }

  /* Below the top of its slider, a row caps something. */
  function isCapped(row) {
    const range = row.querySelector(".limit-range");
    return Boolean(range.max) && !row.dataset.locked && Number(range.value) < Number(range.max);
  }

  function syncLimitRow(row) {
    const range = row.querySelector(".limit-range");

    /* Nothing to choose: the mode needs all of it (see renderLimits). */
    if (row.dataset.locked) {
      range.disabled = true;
      row.querySelector(".limit-value").textContent = "all needed";
      return;
    }

    /* At the top the cap is everything this machine has, shown as that
       amount (8 GB, 16 threads) rather than the rounded slider step. */
    range.disabled = !range.max;
    row.querySelector(".limit-value").textContent = !range.max
      ? "n/a"
      : (isCapped(row) ? range.value : row.dataset.ceiling) + " " + row.dataset.unit;
  }

  function renderLimits(data) {
    const hw = data.hardware || {};
    const limits = data.limits || {};
    const ceilings = limitCeilings(hw);

    /* Every GPU found, with how much memory a model could use on it.
       "shared" marks graphics that borrow system RAM - Apple Silicon
       and most integrated chips - rather than having their own. */
    document.getElementById("limits-hw").textContent = [
      hw.gpu ? hw.gpu.replace(/^NVIDIA GeForce /, "") + (hw.vram_gb ? " " + hw.vram_gb + " GB" : "") : "No GPU",
      hw.cpu_threads + " threads",
      hw.ram_gb ? hw.ram_gb + " GB RAM" : null,
    ].filter(Boolean).join(" · ");

    for (const row of limitRows) {
      const name = row.dataset.limit;
      const range = row.querySelector(".limit-range");
      const ceiling = ceilings[name];

      /* The server's floor is the lowest setting that still works for
         the mode in use - below it a model can't load or every reply
         times out - so the slider simply stops there. */
      const floor = (data.minimums && data.minimums[name]) || Number(row.dataset.min);

      /* The top step is all of it. It is rounded up to a whole step, or a
         machine with 15.3 GB of RAM and 0.5 GB steps could never reach
         it: the slider would stop at 15. */
      const step = Number(row.dataset.step);
      range.min = String(floor);
      range.step = row.dataset.step;
      range.max = ceiling ? String(floor + Math.ceil((ceiling - floor) / step - 1e-9) * step) : "";
      row.dataset.ceiling = ceiling ? String(ceiling) : "";

      /* When the mode's models need every bit of it - Ultra's 20B
         gatherer on an 8 GB card - the lowest and highest settings are
         the same. A slider with nowhere to go draws its handle at the
         left and looks like it is set to the minimum, so the row says
         plainly that there is no cap to choose instead. */
      const locked = Boolean(ceiling) && floor >= ceiling;
      row.dataset.locked = locked ? "1" : "";
      // Kept in the layout (invisible) so the value stays in its column.
      range.style.visibility = locked ? "hidden" : "";
      row.title = locked
        ? "The " + (data.mode || "current") + " mode's models need all " + ceiling +
          " " + row.dataset.unit + " to fit in memory, so this can't be capped."
        : "";

      const value = limits[name];
      range.value = value && ceiling && !locked && value < ceiling ? Math.max(value, floor) : (range.max || floor);
      syncLimitRow(row);
    }

    lowPriorityBox.checked = Boolean(limits.low_priority);

    const notes = data.notes || [];
    limitsNotes.hidden = notes.length === 0;
    limitsNotes.textContent = notes.join("\n");
  }

  async function loadLimits() {
    limitsStatus.textContent = "";
    try {
      const res = await fetch("/limits");
      renderLimits(await res.json());
    } catch (err) {
      limitsStatus.textContent = "Couldn't reach Athena.";
    }
    await loadBenchmark();
  }

  /* ---------------------------------------------------------------
     Benchmark.

     Results stay on show every time the panel opens; nothing is used
     until Apply is pressed. While a run is going the panel polls for
     progress, and the run button becomes Stop.
     --------------------------------------------------------------- */

  const benchResults = document.getElementById("bench-results");
  const benchStatus = document.getElementById("bench-status");
  const benchRun = document.getElementById("bench-run");
  const benchApply = document.getElementById("bench-apply");
  let benchData = null;
  const benchWriter = document.getElementById("bench-writer");
  const benchWriterRow = document.getElementById("bench-writer-row");
  const recoThreads = document.getElementById("reco-threads");
  const recoGpu = document.getElementById("reco-gpu");
  let benchPoll = null;
  let benchRunning = false;

  function benchCell(text, className) {
    const span = document.createElement("span");
    span.className = className;
    span.textContent = text;
    return span;
  }

  function fmtRate(value) {
    if (!value) return "-";
    return value >= 10 ? value.toFixed(0) + " tok/s" : value.toFixed(2) + " tok/s";
  }

  /* Every measured setting of one recommendation, in words. */
  function describeSettings(rec) {
    return [
      rec.threads ? rec.threads + " threads" : null,
      rec.gpu_layers !== undefined && rec.gpu_layers !== null ? rec.gpu_layers + " GPU layers"
        : rec.vram_gb ? rec.vram_gb + " GB GPU"
        : (rec.num_gpu !== undefined && rec.num_gpu !== null ? rec.num_gpu + " GPU layers" : null),
      rec.cores ? rec.cores + " cores" : null,
      rec.num_batch ? "batch " + rec.num_batch : null,
      rec.ubatch ? "batch " + rec.ubatch : null,
      rec.flash_attn !== undefined ? "flash attention " + (rec.flash_attn ? "on" : "off") : null,
      rec.ram_gb ? "RAM " + rec.ram_gb + " GB" : null,
    ].filter(Boolean).join(", ") || "defaults";
  }

  /* Writing speed at the recommended settings. */
  function recommendedSpeed(entry) {
    const rec = entry.recommended || {};
    const configs = entry.configs || [];

    if (entry.kind === "llama.cpp") {
      const row = configs.find((c) => c.n_gen && !c.n_prompt && c.threads === rec.threads
                                      && c.flash_attn === rec.flash_attn
                                      && (c.ram_gb || null) === (rec.ram_gb || null));
      return row ? row.tps : null;
    }

    const same = (a, b) => (a === undefined || a === null ? null : a) === (b === undefined ? null : b);
    const row = configs.find((c) => c.threads === rec.threads && same(c.num_gpu, rec.num_gpu)
                                    && (same(c.num_batch, rec.num_batch) || (!rec.num_batch && c.num_batch === null)));
    return row ? row.gen_tps : null;
  }

  /* Undo only while the recommended settings are what is in use: every
     model's tuning, and each slider at the value Apply sets. Moving a
     slider away (saved or not) brings Apply back. */
  function benchMatches() {
    if (!benchData || !benchData.tuning_matches) return false;
    const wanted = benchData.recommended_limits || {};
    return limitRows.every((row) => {
      const name = row.dataset.limit;
      if (!(name in wanted)) return true;
      return sliderValue(row) === Number(wanted[name]);
    });
  }

  function syncBenchButton() {
    if (!benchData) return;
    const matches = benchMatches();
    benchApply.textContent = matches ? "Undo" : "Apply";
    benchApply.title = matches ? "Back to your previous settings" : "Use the recommended settings";
    if (!benchRunning && !benchData.error && benchData.step !== "Stopped") {
      benchStatus.textContent = matches ? "Applied" : "";
    }
  }

  function renderBenchmark(data) {
    benchData = data;
    benchRunning = Boolean(data.running);
    /* Only Ultra's writer is measured on its own; any other model's
       result is from an earlier version and isn't shown. */
    const models = Object.fromEntries(Object.entries((data.results && data.results.models) || {})
      .filter(([, d]) => d && d.kind === "llama.cpp"));
    const measuredModes = (data.results && data.results.modes) || {};
    const names = Object.keys(models).concat(Object.keys(measuredModes));

    benchResults.innerHTML = "";

    /* One row per mode. Fast, Balanced and Max were measured as modes;
       Ultra shows its gatherer and, once measured, its 235B writer. */
    const modes = (data.modes || []).filter((m) => measuredModes[m.name] || models[m.writer]);
    const modeRec = (mode) => (measuredModes[mode.name] || {}).recommended || null;
    const settingsOf = (name) => (models[name] || {}).recommended || null;
    const short = (rec) => rec ? describeSettings(rec) : "-";

    if (modes.length) {
      ["Mode", "Best settings", "Writing"].forEach((h) =>
        benchResults.appendChild(benchCell(h, "bench-head" + (h === "Mode" ? "" : " bench-num"))));

      for (const mode of modes) {
        const parts = [];
        let speed = null;
        if (modeRec(mode)) {
          parts.push(short(modeRec(mode)));
          speed = modeRec(mode).write_tps ?? null;
        } else if (mode.writer && models[mode.writer]) {
          parts.push("writer: " + short(settingsOf(mode.writer)));
          speed = recommendedSpeed(models[mode.writer]);
        }

        benchResults.appendChild(benchCell(mode.label, "bench-model"));
        benchResults.appendChild(benchCell(parts.join(" · ") || "-", "bench-num"));
        benchResults.appendChild(benchCell(fmtRate(speed), "bench-num"));
      }

      if (data.results.run_at) {
        const when = new Date(data.results.run_at);
        benchResults.appendChild(benchCell(
          isNaN(when) ? data.results.run_at : when.toLocaleString([], {
            day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }),
          "bench-when"));
      }
    }

    /* Inside the tips: the same findings, by mode. */
    const prefix = "Best: ";
    const byThreads = {};
    const gpuLayers = [];
    for (const mode of modes) {
      const rec = modeRec(mode);
      if (!rec) continue;
      if (rec.threads) (byThreads[rec.threads] = byThreads[rec.threads] || []).push(mode.label);
      if (rec.gpu_layers !== undefined && rec.gpu_layers !== null) {
        gpuLayers.push(mode.label + " " + rec.gpu_layers + " layers" + (rec.vram_gb ? " (" + rec.vram_gb + " GB)" : ""));
      } else if (rec.vram_gb) {
        gpuLayers.push(mode.label + " " + rec.vram_gb + " GB");
      } else if (rec.num_gpu !== undefined && rec.num_gpu !== null) {
        gpuLayers.push(mode.label + " " + rec.num_gpu + " layers");
      }
    }
    const threadGroups = Object.keys(byThreads).sort((a, b) => a - b)
      .map((n) => n + " (" + byThreads[n].join(", ") + ")");

    recoThreads.textContent = threadGroups.length ? prefix + threadGroups.join("; ") : "";
    recoGpu.textContent = gpuLayers.length ? prefix + gpuLayers.join("; ") : "";

    benchApply.hidden = names.length === 0 || benchRunning;

    benchWriterRow.hidden = !data.writer || benchRunning;
    benchRun.textContent = benchRunning ? "Stop" : "Run benchmark";

    if (benchRunning) {
      benchStatus.textContent = data.step + " · " + data.done + "/" + data.total;
    } else if (data.error) {
      benchStatus.textContent = "Failed: " + data.error;
    } else if (data.step === "Stopped") {
      benchStatus.textContent = "Stopped";
    }
    syncBenchButton();

    clearInterval(benchPoll);
    benchPoll = benchRunning ? setInterval(loadBenchmark, 2000) : null;
  }

  async function loadBenchmark() {
    try {
      renderBenchmark(await (await fetch("/benchmark")).json());
    } catch (err) {
      /* The rest of the panel still works without it. */
    }
  }

  async function postBenchmark(path, body) {
    try {
      const res = await fetch(path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body || {}),
      });
      const data = await res.json();
      if (data.ok === false) {
        benchStatus.textContent = data.error || "That didn't work.";
        return;
      }
      renderBenchmark(data);
      return data;
    } catch (err) {
      benchStatus.textContent = "Couldn't reach Athena.";
    }
  }

  benchRun.addEventListener("click", () => {
    if (benchRunning) {
      postBenchmark("/benchmark/stop");
    } else {
      postBenchmark("/benchmark", { include_writer: benchWriter.checked });
    }
  });

  benchApply.addEventListener("click", async () => {
    /* Sent as shown, saved or not, so Apply and Undo start from what is
       on screen; they move only the sliders the benchmark sets. */
    const data = await postBenchmark("/benchmark/apply", {
      apply: benchApply.textContent === "Apply",
      limits: limitsBody(),
    });
    await loadLimits();
    if (data && data.reloading && data.reloading.length) {
      benchStatus.textContent = "Reloading " + data.reloading.join(", ");
    }
  });

  function limitsBody() {
    const body = { low_priority: lowPriorityBox.checked };

    for (const row of limitRows) {
      body[row.dataset.limit] = sliderValue(row);
    }
    return body;
  }

  async function saveLimits() {
    const body = limitsBody();

    limitsStatus.textContent = "Saving...";

    try {
      const res = await fetch("/limits", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await res.json();

      if (data.ok) {
        renderLimits(data);
        syncBenchButton();
        limitsStatus.textContent = data.reloading && data.reloading.length
          ? "Saved · reloading " + data.reloading.join(", ")
          : "Saved";
      } else {
        limitsStatus.textContent = data.error || "Those limits weren't accepted.";
      }
    } catch (err) {
      limitsStatus.textContent = "Couldn't reach Athena.";
    }
  }

  function showLimits(open) {
    limitsPanel.hidden = !open;
    limitsToggle.classList.toggle("open", open);
    if (open) {
      showHistory(false);
      loadLimits();
    }
  }

  for (const row of limitRows) {
    row.querySelector(".limit-range").addEventListener("input", () => { syncLimitRow(row); syncBenchButton(); });
  }

  /* Each "i" opens the explanation it names in aria-controls. */
  for (const btn of limitsPanel.querySelectorAll(".info-btn")) {
    btn.addEventListener("click", () => {
      const tip = document.getElementById(btn.getAttribute("aria-controls"));
      tip.hidden = !tip.hidden;
      btn.setAttribute("aria-expanded", String(!tip.hidden));
    });
  }

  limitsToggle.addEventListener("click", () => showLimits(limitsPanel.hidden));
  document.getElementById("limits-close")
    .addEventListener("click", () => showLimits(false));
  document.getElementById("limits-save").addEventListener("click", saveLimits);

  document.addEventListener("click", (e) => {
    if (limitsPanel.hidden) return;
    if (limitsPanel.contains(e.target) || limitsToggle.contains(e.target)) return;
    /* The Ultra notice's Limits button opened this panel, and the same
       click then closed it again on its way past. */
    if (toast.contains(e.target)) return;
    showLimits(false);
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !limitsPanel.hidden) showLimits(false);
  });

  /* Called at the very end of this script, not here: it reaches the
     minimap and the flow diagram, which are set up further down. */
  async function restoreLastConversation() {
    try {
      const res = await fetch("/conversations");
      const data = await res.json();

      if (data.current) {
        await openConversation(data.current);
      }

    } catch (err) {
      /* A missing history is not worth interrupting startup for. */
    }
  }

  /* ---------------------------------------------------------------
     Completion sound. Synthesised with the Web Audio API rather than
     an audio file, so it needs no asset and makes no network request
     - the app is meant to run fully offline.
     --------------------------------------------------------------- */

  let audioCtx = null;

  function beep() {
    if (!soundOn) return;

    try {
      audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
      if (audioCtx.state === "suspended") audioCtx.resume();

      const now = audioCtx.currentTime;

      // Two short notes a fourth apart - a soft "ding-dong" that
      // reads as finished rather than as an alert.
      [[784, 0], [1046, 0.11]].forEach(([freq, offset]) => {
        const osc = audioCtx.createOscillator();
        const gain = audioCtx.createGain();

        osc.type = "sine";
        osc.frequency.value = freq;

        gain.gain.setValueAtTime(0.0001, now + offset);
        gain.gain.exponentialRampToValueAtTime(0.12, now + offset + 0.015);
        gain.gain.exponentialRampToValueAtTime(0.0001, now + offset + 0.28);

        osc.connect(gain);
        gain.connect(audioCtx.destination);

        osc.start(now + offset);
        osc.stop(now + offset + 0.3);
      });
    } catch (e) {
      /* audio is a nicety - never let it break the reply */
    }
  }

  function scrollToBottom() {
    requestAnimationFrame(() => {
      const last = messages.lastElementChild;
      if (last) last.scrollIntoView({ behavior: "smooth", block: "end" });
    });
  }

  function fmtDuration(seconds) {
    if (seconds < 60) return seconds.toFixed(1) + "s";
    // Ultra mode answers can run past an hour; "125m 00s" is hard to read.
    if (seconds >= 3600) {
      const h = Math.floor(seconds / 3600);
      const mins = Math.floor((seconds % 3600) / 60);
      return h + "h " + String(mins).padStart(2, "0") + "m";
    }
    const m = Math.floor(seconds / 60);
    const s = Math.round(seconds % 60);
    return m + "m " + String(s).padStart(2, "0") + "s";
  }

  function addRow(text, who, opts) {
    opts = opts || {};

    const empty = document.getElementById("empty-state");
    if (empty) empty.remove();

    const row = document.createElement("div");
    row.className = "row " + who;

    const label = document.createElement("div");
    label.className = "label";
    label.textContent = who === "user" ? "you" : "athena";
    row.appendChild(label);

    /* "stopped" is styled apart from "error": nothing went wrong, the
       user asked for it. Shown dimmed rather than red. */
    const bubble = document.createElement("div");
    bubble.className = "bubble"
      + (opts.error ? " error" : "")
      + (opts.stopped ? " stopped" : "");

    if (opts.imageDataUrl) {
      const img = document.createElement("img");
      img.src = opts.imageDataUrl;
      img.className = "thumb";
      img.onload = scrollToBottom;
      bubble.appendChild(img);
    }

    const textNode = document.createElement("div");
    textNode.textContent = text;
    bubble.appendChild(textNode);

    /* Find asking "is this the one?": the image itself when it is one,
       and the answers as buttons. A button just sends its words, so
       typing "yes" or "no" works the same. */
    /* Find all: every match, each with its own Open / Show in folder. */
    if (opts.find && opts.find.type === "list" && Array.isArray(opts.find.items) && opts.find.items.length) {
      const list = document.createElement("div");
      list.className = "find-card find-list";
      for (const item of opts.find.items) {
        const entry = document.createElement("div");
        entry.className = "find-item";
        const name = document.createElement("div");
        name.className = "find-item-name";
        name.textContent = item.name + " \u00b7 " + item.modified;
        name.title = item.path;
        entry.appendChild(name);
        if (item.reason) {
          const why = document.createElement("div");
          why.className = "find-item-why";
          why.textContent = item.reason;
          entry.appendChild(why);
        }
        const buttons = document.createElement("div");
        buttons.className = "find-actions";
        const peeks = item.openable === false ? [["Show in folder", true]] : [["Open file", false], ["Show in folder", true]];
        for (const [label, folder] of peeks) {
          const button = document.createElement("button");
          button.type = "button";
          button.textContent = label;
          button.addEventListener("click", async () => {
            try {
              const res = await fetch("/find/open", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ path: item.path, folder }),
              });
              const data = await res.json();
              if (!data.ok) alert(data.error || "Couldn't open it.");
            } catch (err) {
              alert("Couldn't reach Athena to open it.");
            }
          });
          buttons.appendChild(button);
        }
        entry.appendChild(buttons);
        list.appendChild(entry);
      }
      if (!opts.find.done) {
        const more = document.createElement("div");
        more.className = "find-actions";
        for (const [label, words, primary] of [["Keep looking", "keep looking", true], ["Stop", "stop", false]]) {
          const button = document.createElement("button");
          button.type = "button";
          button.textContent = label;
          if (primary) button.className = "primary";
          button.addEventListener("click", () => {
            if (answering || switchingMode) return;
            more.querySelectorAll("button").forEach((b) => (b.disabled = true));
            input.value = words;
            send();
          });
          more.appendChild(button);
        }
        list.appendChild(more);
      }
      bubble.appendChild(list);
    }

    if (opts.find && (opts.find.type === "offer" || opts.find.type === "progress")) {
      const card = document.createElement("div");
      card.className = "find-card";

      if (opts.find.type === "offer" && opts.find.image) {
        const img = document.createElement("img");
        img.src = "/find/preview?path=" + encodeURIComponent(opts.find.path);
        img.alt = opts.find.name || "";
        img.onload = scrollToBottom;
        card.appendChild(img);
      }

      /* For a document: the lines that matched. */
      if (opts.find.type === "offer" && opts.find.snippet) {
        const quote = document.createElement("blockquote");
        quote.className = "find-snippet";
        quote.textContent = opts.find.snippet;
        card.appendChild(quote);
      }

      const actions = document.createElement("div");
      actions.className = "find-actions";
      const choices = opts.find.type === "offer"
        ? [["Yes, that's it", "yes", true], ["No, keep looking", "no", false], ["Stop", "stop", false]]
        : [["Keep looking", "keep looking", true], ["Stop", "stop", false]];

      for (const [label, words, primary] of choices) {
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = label;
        if (primary) button.className = "primary";
        button.addEventListener("click", () => {
          if (answering || switchingMode) return;
          actions.querySelectorAll("button").forEach((b) => (b.disabled = true));
          input.value = words;
          send();
        });
        actions.appendChild(button);
      }

      /* Open the offered file, or its folder, to check it is the right
         one - instead of copying the path into Explorer. Only works
         while it is still the file on offer. */
      if (opts.find.type === "offer") {
        const peek = document.createElement("div");
        peek.className = "find-actions";
        const peeks = opts.find.openable === false
          ? [["Show in folder", true]]
          : [["Open file", false], ["Show in folder", true]];
        for (const [label, folder] of peeks) {
          const button = document.createElement("button");
          button.type = "button";
          button.textContent = label;
          button.addEventListener("click", async () => {
            try {
              const res = await fetch("/find/open", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ path: opts.find.path, folder }),
              });
              const data = await res.json();
              if (!data.ok) alert(data.error || "Couldn't open it.");
            } catch (err) {
              alert("Couldn't reach Athena to open it.");
            }
          });
          peek.appendChild(button);
        }
        card.appendChild(peek);
      }

      card.appendChild(actions);
      bubble.appendChild(card);
    }

    /* Code waiting for a yes: the buttons send the words, so typing
       "run it" or "don't run" works the same. */
    if (opts.approval && opts.approval.type === "approve") {
      const card = document.createElement("div");
      card.className = "find-card";
      const actions = document.createElement("div");
      actions.className = "find-actions";
      for (const [label, words, primary] of [["Run it", "run it", true], ["Don't run", "don't run", false]]) {
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = label;
        if (primary) button.className = "primary";
        button.addEventListener("click", () => {
          if (answering || switchingMode) return;
          actions.querySelectorAll("button").forEach((b) => (b.disabled = true));
          input.value = words;
          send();
        });
        actions.appendChild(button);
      }
      card.appendChild(actions);
      bubble.appendChild(card);
    }

    row.appendChild(bubble);

    /* Copy an answer as plain text. */
    if (who === "athena" && !opts.error && text) {
      const copy = document.createElement("button");
      copy.type = "button";
      copy.className = "copy-btn";
      copy.textContent = "Copy";
      copy.title = "Copy this answer";
      copy.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(text);
          copy.textContent = "Copied";
        } catch (err) {
          copy.textContent = "Couldn't copy";
        }
        setTimeout(() => (copy.textContent = "Copy"), 1500);
      });
      row.appendChild(copy);
    }

    if (who === "athena" && Array.isArray(opts.sources) && opts.sources.length) {
      const sources = document.createElement("details");
      sources.className = "sources";

      const summary = document.createElement("summary");
      summary.textContent = opts.sources.length === 1
        ? "1 verified source"
        : opts.sources.length + " verified sources";
      sources.appendChild(summary);

      const links = document.createElement("div");
      links.className = "source-links";

      opts.sources.forEach((source) => {
        const item = document.createElement(source.url ? "a" : "span");
        item.textContent = source.label || source.url || source.path || "Source";
        if (source.url) {
          item.href = source.url;
          item.target = "_blank";
          item.rel = "noopener noreferrer";
        } else if (source.path) {
          item.title = source.path;
        }
        links.appendChild(item);
      });

      sources.appendChild(links);
      row.appendChild(sources);
    }

    /* Athena's replies always get a meta line, even with no stats to
       put in it, because the redo button lives there. */
    if ((opts.meta && opts.meta.length) || who === "athena") {
      const meta = document.createElement("div");
      meta.className = "meta";

      (opts.meta || []).forEach((item) => {
        const s = document.createElement("span");
        s.textContent = item;
        meta.appendChild(s);
      });

      /* Not on "Stopped." or an error: those turns were never saved,
         so redo took back the PREVIOUS answer instead and asked that
         question again under the wrong one. */
      if (who === "athena" && !opts.stopped && !opts.error) {
        const again = document.createElement("button");
        again.className = "redo";
        again.type = "button";
        again.title = "Answer again, forgetting this attempt";
        again.textContent = "redo";
        again.addEventListener("click", redo);
        meta.appendChild(again);

        const change = document.createElement("button");
        change.className = "redo edit-last";
        change.type = "button";
        change.title = "Edit your message and answer it again";
        change.textContent = "edit";
        change.addEventListener("click", startEditingLast);
        meta.appendChild(change);
      }

      row.appendChild(meta);
    }

    messages.appendChild(row);
    addMinimapBlock(row, who, text, opts.error);

    /* Only the newest reply carries the button. Redoing an older one
       would mean discarding everything said since, which is a
       different and much bigger promise than "try that again". */
    if (who === "athena") {
      if (lastAthenaRow) {
        lastAthenaRow.querySelectorAll(".redo").forEach((b) => b.remove());
      }
      lastAthenaRow = row;
    }
    if (who === "user") lastUserRow = row;

    scrollToBottom();
  }

  /* "edit": the last question goes back into the box. Sending then
     replaces it - the server drops the old question and answer from
     the conversation (/edit), so the model never sees the old one. */
  function startEditingLast() {
    if (answering || switchingMode || !lastUserRow) return;
    const bubble = lastUserRow.querySelector(".bubble");
    input.value = bubble ? bubble.textContent : "";
    editingLast = true;
    input.classList.add("editing");
    input.placeholder = "Edit your message - Enter to answer again, Esc to cancel";
    input.focus();
    input.dispatchEvent(new Event("input"));
  }

  function stopEditingLast() {
    editingLast = false;
    input.classList.remove("editing");
    input.placeholder = "Talk to Athena...";
  }

  input.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && editingLast) {
      e.preventDefault();
      input.value = "";
      stopEditingLast();
    }
  });

  /* Takes a row off screen and out of the minimap together, so the
     two cannot end up disagreeing about what the conversation is. */
  function removeRow(row) {
    const index = minimapPairs.findIndex((p) => p.row === row);

    if (index !== -1) {
      minimapPairs[index].block.remove();
      minimapPairs.splice(index, 1);
    }

    row.remove();
    updateMinimapViewport();
  }

  /* ---------------------------------------------------------------
     Minimap. One block per message, sized from how long the message
     is, so the rail reads as the shape of the conversation. There is
     deliberately no text in it - the blocks carry position and length,
     and clicking one jumps to that message.
     --------------------------------------------------------------- */

  /* <main> is the element that actually scrolls, so it is the one the
     viewport marker has to read its position from. */
  const main = document.querySelector("main");

  const rail = document.getElementById("rail");
  const minimap = document.getElementById("minimap");
  const minimapBlocks = document.getElementById("minimap-blocks");
  const minimapViewport = document.getElementById("minimap-viewport");

  /* Turns a message length into a block height. Short replies get a
     small block, long ones a tall block, but the growth tapers so a
     single enormous answer cannot swallow the whole rail. */
  function blockHeight(text) {
    const length = (text || "").length;
    /* SIZE: the 14 is the smallest block, 2.8 how fast they grow with
       message length, and 84 the tallest any block may get. */
    return Math.round(Math.min(84, 14 + Math.sqrt(length) * 2.8));
  }

  /* Every block paired with the message it stands for. The viewport
     marker is worked out from these rather than from scroll position
     alone: block heights are deliberately not to scale (a huge answer
     is capped), so a straight scrollTop-to-rail ratio drifts out of
     step with what is actually on screen. */
  const minimapPairs = [];

  function addMinimapBlock(row, who, text, isError) {
    const block = document.createElement("button");
    block.type = "button";
    block.className = "mm-block " + who + (isError ? " error" : "");
    block.style.height = blockHeight(text) + "px";

    /* No label and no title: the user asked for shapes only. The
       button still needs a name for screen readers, which is what
       aria-label is for - it is never drawn on screen. */
    block.setAttribute("aria-label",
      who === "user" ? "Jump to your message" : "Jump to Athena's reply");

    block.addEventListener("click", () => {
      row.scrollIntoView({ behavior: "smooth", block: "center" });
    });

    minimapBlocks.appendChild(block);
    minimapPairs.push({ row: row, block: block });

    /* Shown as soon as there is something to map.

       This used to be switched on once when the page loaded, which
       stopped working the moment conversations could be reloaded:
       clearConversation() turns the rail off, and restoring the last
       conversation on startup calls it - so the minimap disappeared on
       every load and never came back. Tying it to the blocks means it
       cannot get out of step with whether any exist. */
    rail.classList.add("on");

    updateMinimapViewport();
  }

  /* The pale window marking which messages are on screen right now.
     It is drawn around the blocks whose messages are actually visible,
     so it always lines up with real blocks instead of landing between
     them. */
  function updateMinimapViewport() {
    if (!minimapPairs.length) return;

    const view = main.getBoundingClientRect();
    const railTop = minimapBlocks.getBoundingClientRect().top;

    let first = null;
    let last = null;

    for (const pair of minimapPairs) {
      const box = pair.row.getBoundingClientRect();

      /* Any overlap at all counts as visible - a message half off the
         bottom of the screen is still partly being read. */
      if (box.bottom > view.top && box.top < view.bottom) {
        if (first === null) first = pair.block;
        last = pair.block;
      }
    }

    /* Between two messages with neither overlapping - rare, but the
       marker should hold still rather than vanish. */
    if (!first) return;

    const top = first.getBoundingClientRect().top - railTop;
    const bottom = last.getBoundingClientRect().bottom - railTop;

    /* Padded slightly so the outline sits around the blocks rather
       than exactly on their edges. */
    minimapViewport.style.top = Math.round(top - 3) + "px";
    minimapViewport.style.height = Math.round(bottom - top + 6) + "px";
  }

  main.addEventListener("scroll", updateMinimapViewport, { passive: true });

  /* The rail is positioned against the window, so it needs the real
     header and footer heights to know where to stop. Measured rather
     than guessed, because both change with the font sizes above. */
  function measureChrome() {
    const header = document.querySelector("header");
    const footer = document.querySelector("footer");
    document.documentElement.style.setProperty(
      "--header-h", (header ? header.offsetHeight : 90) + "px");
    document.documentElement.style.setProperty(
      "--footer-h", (footer ? footer.offsetHeight : 150) + "px");
    updateMinimapViewport();
  }

  /* ---------------------------------------------------------------
     The pipeline diagram.

     Steps light up from the "key" the server sends with each stage,
     never from the wording, so adding a capability with new wording
     cannot quietly stop the diagram working.

     Steps stay lit once passed, so at the end of a turn the diagram
     shows the route the request actually took - and a chat reply
     visibly leaves plan, run and verify dark.
     --------------------------------------------------------------- */

  const flowRail = document.getElementById("flow-rail");

  const node = (id) => document.getElementById(id);
  const pipe = (id) => document.getElementById(id);

  /* Which node each stage key lights, and which pipe leads into it.
     Keys come from the server; nothing here matches on wording. */
  const FLOW_NODES = {
    route:   "n-route",
    plan:    "n-plan",
    run:     "n-run",
    compose: "n-compose",
    verify:  "n-verify",
  };

  const ALL_NODES = ["n-message", "n-route", "n-chat", "n-plan", "n-run",
                     "n-compose", "n-verify", "n-answer"];

  const ALL_PIPES = ["p-msg-route", "p-route-chat", "p-route-plan",
                     "p-plan-run", "p-run-plan", "p-chat-compose",
                     "p-compose-answer", "p-run-compose",
                     "p-compose-verify", "p-verify-answer"];

  /* Whether this turn has gone down the lookup branch. It decides
     which way "compose" was reached: through plan and run, or straight
     across from chat. */
  let tookLookupBranch = false;

  /* ---- capabilities, listed inside the run node ----

     The run node grows a line for each capability the turn uses, and
     everything below it shifts down by the same amount so the diagram
     stays joined up. Geometry is kept here rather than in the markup
     because the node's height is not known until the request runs. */

  const SVG_NS = "http://www.w3.org/2000/svg";
  const runRect = document.getElementById("run-rect");
  const runTools = document.getElementById("run-tools");
  const lower = document.getElementById("lower");
  const lowerPipes = document.getElementById("lower-pipes");
  const flowSvg = document.getElementById("flow-svg");

  const RUN_TOP = 226;        /* where the execute box starts */
  const RUN_BASE_H = 32;      /* its height with no capabilities */
  const TOOL_LINE = 17;       /* SIZE: height of one capability line */
  const BASE_VIEW_H = 520;    /* diagram height with no capabilities */
  const COMPOSE_TOP = 316;    /* where compose sits before shifting */
  const IDLE_VIEW_H = 205;    /* compact trace height between requests */

  /* Technical capability IDs are useful in logs but visually noisy. The
     pipeline uses plain names and keeps the exact ID in an SVG tooltip. */
  const TOOL_LABELS = {
    "filesystem.search": "file search",
    "filesystem.read": "document read",
    "filesystem.list": "list folder",
    "filesystem.exists": "check path",
    "filesystem.info": "file details",
    "filesystem.semantic_search": "meaning search",
    "web.search": "web research",
    "weather.current": "weather",
    "finance.quote": "market price",
    "finance.exchange": "exchange rate",
    "system.datetime": "date & time",
    "system.timezone": "time zone",
    "code.generate": "write code",
    "code.run": "run code",
    "python.run": "run program",
    "image.analyze": "image analysis",
  };

  let currentToolExtra = 0;
  let flowCollapseTimer = null;
  let flowPinned = false;
  let hasCompletedFlow = false;
  let lastFlowOutcome = "complete";

  function updateFlowViewBox(detailed) {
    flowSvg.setAttribute(
      "viewBox",
      "0 0 280 " + (detailed ? BASE_VIEW_H + currentToolExtra : IDLE_VIEW_H)
    );
  }

  function setFlowMode(mode) {
    flowRail.classList.remove(
      "idle", "working", "complete", "failed", "stopped", "pinned"
    );
    flowRail.classList.add(mode);

    if (flowPinned && mode !== "working") {
      flowRail.classList.add("pinned");
    }

    const detailed = mode !== "idle" || flowPinned;
    updateFlowViewBox(detailed);

    if (mode === "working") {
      flowRail.setAttribute("aria-label", "Athena is processing this request.");
    } else if (mode === "failed") {
      flowRail.setAttribute(
        "aria-label", "The request failed. Click to collapse its pipeline."
      );
    } else if (mode === "stopped") {
      flowRail.setAttribute(
        "aria-label", "The request was stopped. Click to collapse its pipeline."
      );
    } else if (detailed) {
      flowRail.setAttribute(
        "aria-label", "Processing pipeline expanded. Click to collapse it."
      );
    } else {
      flowRail.setAttribute(
        "aria-label", "Processing pipeline. Click to expand the last route."
      );
    }
  }

  function scheduleFlowCollapse() {
    clearTimeout(flowCollapseTimer);
    flowCollapseTimer = setTimeout(() => {
      if (!flowPinned) setFlowMode("idle");
    }, 8000);
  }

  function layoutTools(tools, running) {
    tools = tools || [];

    /* Nothing to redraw if the picture would be identical. */
    const signature = tools.join("|") + (running ? "|R" : "");
    if (runTools.dataset.shown === signature) return;
    runTools.dataset.shown = signature;

    while (runTools.firstChild) runTools.removeChild(runTools.firstChild);

    const extra = tools.length * TOOL_LINE;
    currentToolExtra = extra;

    runRect.setAttribute("height", RUN_BASE_H + extra);

    tools.forEach((tool, i) => {
      const row = document.createElementNS(SVG_NS, "g");
      row.setAttribute("class", "run-tool-row");

      const title = document.createElementNS(SVG_NS, "title");
      title.textContent = tool;

      const text = document.createElementNS(SVG_NS, "text");
      text.setAttribute("x", 210);
      /* Below "use tools", one friendly line per capability. */
      text.setAttribute("y", RUN_TOP + RUN_BASE_H + i * TOOL_LINE + 12);
      text.setAttribute("class",
        "run-tool" + (running && i === tools.length - 1 ? " live" : ""));
      text.textContent = TOOL_LABELS[tool] || tool.replaceAll(".", " ");

      row.appendChild(title);
      row.appendChild(text);
      runTools.appendChild(row);
    });

    /* Everything downstream moves by the amount the node grew. */
    const shift = "translate(0," + extra + ")";
    lower.setAttribute("transform", shift);
    lowerPipes.setAttribute("transform", shift);

    /* The two pipes feeding compose start above the shift and end
       below it, so they are redrawn rather than moved. */
    const composeTop = COMPOSE_TOP + extra;

    pipe("p-run-compose").setAttribute("d",
      "M210," + (RUN_TOP + RUN_BASE_H + extra) +
      " C210," + (composeTop - 21) +
      " 140," + (composeTop - 28) +
      " 140," + composeTop);

    pipe("p-chat-compose").setAttribute("d",
      "M60,184 C60," + (composeTop - 26) +
      " 140," + (composeTop - 31) +
      " 140," + composeTop);

    updateFlowViewBox(!flowRail.classList.contains("idle") || flowPinned);
  }

  function resetFlow() {
    clearTimeout(flowCollapseTimer);
    flowPinned = false;
    ALL_NODES.forEach((id) =>
      node(id).classList.remove("active", "done", "halted"));
    ALL_PIPES.forEach((id) =>
      pipe(id).classList.remove("flowing", "done", "halted"));
    tookLookupBranch = false;
    layoutTools([], false);
    setFlowMode("working");
  }

  /* Whatever was flowing has now been travelled. */
  function settlePipes(outcomeClass = "done") {
    ALL_PIPES.forEach((id) => {
      const el = pipe(id);
      if (el.classList.contains("flowing")) {
        el.classList.remove("flowing");
        el.classList.add(outcomeClass);
      }
    });
  }

  function activate(nodeId, pipeIds) {
    /* Whatever was running has finished, so it becomes done rather
       than going dark - the pipeline is a loop, not a line, and "run"
       must not un-light when the planner comes back round. */
    ALL_NODES.forEach((id) => {
      const el = node(id);
      if (el.classList.contains("active")) {
        el.classList.remove("active");
        el.classList.add("done");
      }
    });

    settlePipes();

    (pipeIds || []).forEach((id) => {
      pipe(id).classList.remove("done");
      pipe(id).classList.add("flowing");
    });

    node(nodeId).classList.add("active");
  }

  function markFlow(key) {
    const nodeId = FLOW_NODES[key];
    if (!nodeId) return;

    if (key === "route") {
      node("n-message").classList.add("done");
      activate("n-route", ["p-msg-route"]);
      return;
    }

    if (key === "plan") {
      tookLookupBranch = true;
      node("n-message").classList.add("done");
      node("n-route").classList.add("done");
      /* Coming back to plan after a tool is the loop, not the branch. */
      const via = node("n-run").classList.contains("done")
        ? ["p-run-plan"]
        : ["p-route-plan"];
      activate("n-plan", via);
      return;
    }

    if (key === "run") {
      tookLookupBranch = true;
      activate("n-run", ["p-plan-run"]);
      return;
    }

    if (key === "compose") {
      node("n-message").classList.add("done");
      node("n-route").classList.add("done");

      if (tookLookupBranch) {
        activate("n-compose", ["p-run-compose"]);
      } else {
        /* The short path: straight from route through chat, with plan
           and run never touched. */
        node("n-chat").classList.add("done");
        pipe("p-route-chat").classList.add("done");
        activate("n-compose", ["p-chat-compose"]);
      }
      return;
    }

    if (key === "verify") {
      activate("n-verify", ["p-compose-verify"]);
    }
  }

  /* At the end of a turn the last stage becomes done, the answer
     endpoint lights, and nothing is left flowing. */
  function settleFlow(outcome = "complete") {
    ALL_NODES.forEach((id) => {
      const el = node(id);
      if (el.classList.contains("active")) {
        el.classList.remove("active");
        el.classList.add(outcome === "complete" ? "done" : "halted");
      }
    });

    settlePipes(outcome === "complete" ? "done" : "halted");

    if (outcome === "complete" && node("n-compose").classList.contains("done")) {
      if (node("n-verify").classList.contains("done")) {
        pipe("p-verify-answer").classList.add("done");
      } else {
        /* Ordinary chat never runs evidence verification. */
        pipe("p-compose-answer").classList.add("done");
      }
      node("n-answer").classList.add("done");
    }

    hasCompletedFlow = true;
    lastFlowOutcome = outcome;
    setFlowMode(outcome);
    scheduleFlowCollapse();
  }

  /* The pipeline is always available, but stays compact between turns.
     Click or press Enter/Space to inspect or collapse the last route. */
  flowRail.classList.add("on");
  setFlowMode("idle");

  function toggleFlowDetails() {
    if (flowRail.classList.contains("working") || !hasCompletedFlow) return;

    clearTimeout(flowCollapseTimer);

    if (flowRail.classList.contains("idle")) {
      flowPinned = true;
      setFlowMode(lastFlowOutcome);
    } else {
      flowPinned = false;
      setFlowMode("idle");
    }
  }

  flowRail.addEventListener("click", toggleFlowDetails);
  flowRail.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" && event.key !== " ") return;
    event.preventDefault();
    toggleFlowDetails();
  });

  measureChrome();
  window.addEventListener("resize", measureChrome);

  /* The footer grows as the textarea does, which moves the bottom of
     the rail, so remeasure whenever it changes size. */
  if (window.ResizeObserver) {
    const footerEl = document.querySelector("footer");
    if (footerEl) new ResizeObserver(measureChrome).observe(footerEl);
  }

  /* ---------------------------------------------------------------
     Thinking indicator. The stage label comes from the server's
     /status endpoint, so it reports what the agent is genuinely
     doing (searching, reading a file, composing) rather than
     cycling through plausible-sounding words on a timer.
     --------------------------------------------------------------- */

  let thinkingRow = null;
  let tickTimer = null;
  let pollTimer = null;
  let startedAt = 0;

  function startThinking() {
    startedAt = performance.now();

    const empty = document.getElementById("empty-state");
    if (empty) empty.remove();

    thinkingRow = document.createElement("div");
    thinkingRow.className = "row athena";
    thinkingRow.innerHTML =
      '<div class="label">athena</div>' +
      '<div class="thinking">' +
        '<div class="dots"><i></i><i></i><i></i></div>' +
        '<div class="stage">Thinking</div>' +
        '<div class="elapsed">0.0s</div>' +
      '</div>';

    messages.appendChild(thinkingRow);
    scrollToBottom();

    /* No status pill for an ordinary reply - the thinking
       indicator in the conversation already reports the stage. */

    /* A fresh turn starts a fresh run through the pipeline. */
    resetFlow();

    tickTimer = setInterval(() => {
      const secs = (performance.now() - startedAt) / 1000;
      const el = thinkingRow && thinkingRow.querySelector(".elapsed");
      if (el) el.textContent = fmtDuration(secs);
    }, 100);

    pollStage();
    pollTimer = setInterval(pollStage, 500);
  }

  async function pollStage() {
    try {
      const res = await fetch("/status");
      if (!res.ok) return;

      const data = await res.json();

      /* The reply arrived while this poll was in flight. Lighting the
         diagram now would show work as still running. */
      if (!thinkingRow) return;

      const el = thinkingRow.querySelector(".stage");

      if (el && data.stage && data.stage !== "idle") {
        el.textContent = data.stage;
      }

      /* Light the diagram from the key, not the sentence. */
      if (data.key && data.key !== "idle") markFlow(data.key);

      layoutTools(data.tools, true);
    } catch (e) {
      /* the reply itself is what matters - ignore polling blips */
    }
  }

  function stopThinking(outcome = "complete") {
    clearInterval(tickTimer);
    clearInterval(pollTimer);
    tickTimer = pollTimer = null;

    if (thinkingRow) thinkingRow.remove();
    thinkingRow = null;

    /* Leaves the route the request took on screen, with nothing still
       pulsing as though work were continuing. */
    settleFlow(outcome);

    /* One last read, so a capability that ran between polls still
       appears, and nothing is left marked as running. */
    fetch("/status")
      .then((r) => r.json())
      .then((d) => layoutTools(d.tools, false))
      .catch(() => {});


  }

  document.addEventListener("paste", (e) => {
    const items = e.clipboardData.items;
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        const file = item.getAsFile();
        const reader = new FileReader();
        reader.onload = () => {
          pendingImageBase64 = reader.result.split(",")[1];
          pendingImageEl.src = reader.result;
          pendingImageContainer.style.display = "block";
        };
        reader.readAsDataURL(file);
      }
    }
  });

  function setAnswering(on) {
    answering = on;
    sendBtn.classList.toggle("busy", on);
    sendBtn.title = on ? "Stop" : "Send";
    sendBtn.setAttribute("aria-label", on ? "Stop" : "Send");
    modeButton.disabled = on || switchingMode;
    focusButton.disabled = on;
    if (on) {
      showModeMenu(false);
      showFocusMenu(false);
    }
  }

  async function stop() {
    if (!answering) return;

    /* Told to stop first, then abandoned. The other order works too,
       but leaves a moment where the page has stopped listening while
       the model is still going, and a mode switch in that gap would
       pull the model out from under a turn that is still running. */
    try {
      const response = await fetch("/stop", { method: "POST" });
      const result = await response.json();

      /* If the server already committed the answer, aborting here
         would hide a real reply while leaving it in conversation
         memory. Let that completed response arrive instead. */
      if (!result.ok) return;
    } catch (err) {
      /* Nothing useful to do: the local abort below still frees the
         page, which is the part the user is waiting to see. */
    }

    if (inFlight) inFlight.abort();
  }

  /* Puts a reply on screen with its stats. Shared by send() and
     redo(), which differ only in what they ask the server for. */
  function renderReply(data, wallSeconds) {
    const meta = [fmtDuration(data.seconds || wallSeconds)];

    if (data.tokens) {
      /* Three numbers that add up to the total, each meaning exactly
         one thing: prompt tokens the model read, prompt tokens Ollama
         served from its cache without reading, and tokens written.

         Two earlier attempts got this wrong in opposite directions.
         "9,137 tokens" counted cached tokens as if they were work,
         since Ollama re-reports a cached prefix in full. Replacing it
         with "19 tokens" next to "1,975 in / 19 out" read as a
         contradiction, and the 19 was the written tokens counted
         twice - once as "computed", once as "out". */
      const read = data.read_tokens || 0;
      const reused = data.cached_tokens || 0;
      const written = data.output_tokens || 0;

      meta.push(
        read.toLocaleString() + " read"
        + (reused > 0 ? " · " + reused.toLocaleString() + " reused" : "")
        + " · " + written.toLocaleString() + " written"
      );

      /* The header counts real work only - what was read plus what was
         written - or the session total drifts further from the truth
         with every message. Cached tokens are deliberately left out. */
      sessionTokens += read + written;
      sessionTokensEl.textContent = sessionTokens.toLocaleString();
    }

    if (data.model_calls) {
      meta.push(data.model_calls +
        (data.model_calls === 1 ? " model call" : " model calls"));
    }

    addRow(data.response, "athena", {
      meta,
      stopped: data.stopped,
      error: data.error,
      sources: data.sources || [],
      find: data.find || null,
      approval: data.approval || null
    });

    /* No chime for stopped or failed work - the sound means "your answer is
       ready", and neither outcome produced one. */
    if (!data.stopped && !data.error) {
      beep();
      speak(data.response);
    }
  }

  /* Ask the last question again and forget the first answer.

     The visible half is only half the point. The server drops the
     earlier attempt from the conversation entirely, so it is not
     quoted back to the model on later turns as something already
     settled - which is what makes a wrong answer keep influencing
     everything after it. */
  async function redo() {
    if (answering || switchingMode) return;

    /* The reply being replaced goes now rather than when the new one
       arrives, so it is clear which answer is being reconsidered. */
    if (lastAthenaRow) {
      removeRow(lastAthenaRow);
      lastAthenaRow = null;
    }

    setAnswering(true);
    startThinking();
    inFlight = new AbortController();

    try {
      const res = await fetch("/retry", {
        method: "POST",
        signal: inFlight.signal
      });

      const wallSeconds = (performance.now() - startedAt) / 1000;
      const data = await res.json();
      stopThinking(!res.ok || data.error
        ? "failed"
        : (data.stopped ? "stopped" : "complete"));

      if (!res.ok) {
        addRow("Athena couldn't redo that (server error " + res.status + ").",
               "athena", { error: true });
        return;
      }

      renderReply(data, wallSeconds);

    } catch (err) {
      stopThinking(err && err.name === "AbortError" ? "stopped" : "failed");

      if (err && err.name === "AbortError") {
        addRow("Stopped.", "athena", { stopped: true });
      } else {
        addRow("Error: " + err, "athena", { error: true });
      }

    } finally {
      inFlight = null;
      setAnswering(false);
      input.focus();
    }
  }

  async function send() {
    /* Blocked during a model swap. Enter calls this directly, so the
       disabled send button alone would not stop it. */
    if (switchingMode) return;

    const text = input.value.trim();
    if (!text && !pendingImageBase64) return;
    if (sendBtn.disabled) return;

    const imageDataUrl = pendingImageContainer.style.display === "block"
      ? pendingImageEl.src
      : null;

    const replacing = editingLast && text && !pendingImageBase64;
    stopEditingLast();
    if (replacing) {
      if (lastAthenaRow) { removeRow(lastAthenaRow); lastAthenaRow = null; }
      if (lastUserRow) { removeRow(lastUserRow); lastUserRow = null; }
    }

    addRow(text || "(image)", "user", { imageDataUrl });

    input.value = "";
    input.style.height = "auto";
    setAnswering(true);

    const payload = { message: text || "Describe this image." };
    if (pendingImageBase64) payload.image = pendingImageBase64;

    pendingImageBase64 = null;
    pendingImageEl.src = "";
    pendingImageContainer.style.display = "none";

    startThinking();

    inFlight = new AbortController();

    try {
      const res = await fetch(replacing ? "/edit" : "/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: inFlight.signal
      });

      const wallSeconds = (performance.now() - startedAt) / 1000;
      const data = await res.json();
      stopThinking(!res.ok || data.error
        ? "failed"
        : (data.stopped ? "stopped" : "complete"));

      if (!res.ok) {
        addRow(
          "Athena couldn't complete that request (server error " + res.status + ").",
          "athena",
          { error: true, meta: [fmtDuration(wallSeconds)] }
        );
        return;
      }

      renderReply(data, wallSeconds);

    } catch (err) {
      stopThinking(err && err.name === "AbortError" ? "stopped" : "failed");

      /* An abort is the stop button working, not a failure. The
         server was already told and answers the request itself, but
         that reply is discarded once the page has stopped listening -
         so the transcript entry is written here instead. */
      if (err && err.name === "AbortError") {
        addRow("Stopped.", "athena", {
          stopped: true,
          meta: [fmtDuration((performance.now() - startedAt) / 1000)]
        });
      } else {
        addRow("Error: " + err, "athena", { error: true });
      }

    } finally {
      inFlight = null;
      setAnswering(false);
      input.focus();
    }
  }

  /* One handler for both jobs, matching the one button. */
  sendBtn.addEventListener("click", () => (answering ? stop() : send()));

  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();

      /* Enter does not stop a running reply, only sends. Stopping is
         destructive and the key is pressed by reflex - it would be
         far too easy to throw away an answer that was nearly there.
         Escape does that instead, where a mistake costs nothing. */
      if (!answering) send();
    }

    if (e.key === "Escape" && answering) {
      e.preventDefault();
      stop();
    }
  });

  input.addEventListener("input", () => {
    input.style.height = "auto";
    input.style.height = input.scrollHeight + "px";
  });

  removeImageBtn.addEventListener("click", () => {
    pendingImageBase64 = null;
    pendingImageEl.src = "";
    pendingImageContainer.style.display = "none";
  });

  document.addEventListener("click", (e) => {
    if (e.target.classList.contains("suggestion")) {
      input.value = e.target.textContent;
      input.focus();
      send();
    }
  });

  input.focus();

  /* Last, so everything it touches - the minimap, the flow diagram -
     already exists.

     Reopening whatever was last being talked about matters more here
     than in most programs: Athena restarts on every code change, and
     coming back to a blank window each time would make the history
     feel like an archive rather than somewhere work continues. */
  modesReady.finally(resumeOrRestore);

  /* After a reload mid-reply the page used to look idle: no stop
     button, Escape did nothing, and the reopen failed because the turn
     still held the server. An Ultra answer could run on for hours with
     no way to stop it. If a reply is running, the page re-attaches to
     it - stage, timer and Stop all work - and reopens the conversation
     once it is done. */
  async function resumeOrRestore() {
    let status = null;

    try {
      status = await (await fetch("/status")).json();
    } catch (err) {
      /* Fall through to an ordinary restore. */
    }

    if (!status || !status.stage || status.stage === "idle") {
      restoreLastConversation();
      return;
    }

    setAnswering(true);
    startThinking();

    const wait = setInterval(async () => {
      try {
        const now = await (await fetch("/status")).json();
        if (now.stage && now.stage !== "idle") return;
      } catch (err) {
        return;
      }
      clearInterval(wait);
      stopThinking();
      setAnswering(false);
      restoreLastConversation();
    }, 2000);
  }
