-- Overtone mpv plugin: real-time 48 kHz audio restoration with live A/B toggle.
-- Default hotkeys:
--   Alt+o  Toggle Overtone ON / OFF (instant A/B switch once loaded)
--   Alt+O  Switch between small (fast, default) and base (higher quality)

local mp = require("mp")
local options = require("mp.options")
local utils = require("mp.utils")

local opts = {
    python_bin = "python3",
    model = "small",         -- "small" (18.7M, faster) or "base" (30.8M)
    fp16 = true,
    steps = 2,
    device = "auto",
    auto_enable = false,     -- set yes in script-opts/overtone.conf to auto-enable
    idle_timeout = 1800,
    state_file = "",
}
options.read_options(opts, "overtone")

local orig_aid = nil
local orig_stream_idx = 0
local overtone_aid = nil
local overtone_model_loaded = nil
local starting_server = false
local poll_timer = nil

local function osd(msg, secs)
    mp.osd_message(msg, secs or 2.5)
end

local function url_encode(str)
    return (str:gsub("([^%w%-_%.~])", function(c)
        return string.format("%%%02X", string.byte(c))
    end))
end

local function get_state_file()
    if opts.state_file and opts.state_file ~= "" then
        return opts.state_file
    end
    local xdg = os.getenv("XDG_CACHE_HOME")
    if xdg and xdg ~= "" then
        return utils.join_path(xdg, "overtone/mpv-server.json")
    end
    local home = os.getenv("HOME") or os.getenv("USERPROFILE") or ""
    return utils.join_path(home, ".cache/overtone/mpv-server.json")
end

local function read_server_state()
    local f = io.open(get_state_file(), "r")
    if not f then
        return nil
    end
    local raw = f:read("*a")
    f:close()
    if not raw or raw == "" then
        return nil
    end
    local data = utils.parse_json(raw)
    if type(data) ~= "table" or not data.port or not data.token then
        return nil
    end
    return data
end

local function get_media_path()
    local path = mp.get_property("path")
    if not path or path == "" then
        return nil
    end
    -- Already an HTTP/HTTPS URL or absolute path
    if path:match("^https?://") or path:match("^/") or path:match("^[A-Za-z]:[/\\]") then
        return path
    end
    local wd = mp.get_property("working-directory")
    if wd and wd ~= "" then
        return utils.join_path(wd, path)
    end
    return path
end

local function detect_current_audio_stream_idx()
    local cur_aid = mp.get_property_number("aid")
    local tracks = mp.get_property_native("track-list") or {}
    local idx = 0
    for _, t in ipairs(tracks) do
        if t.type == "audio" and not t.external then
            if t.id == cur_aid then
                return idx
            end
            idx = idx + 1
        end
    end
    return 0
end

local function ping_server(state, cb)
    local url = string.format(
        "http://%s:%d/health?token=%s",
        state.host or "127.0.0.1",
        state.port,
        url_encode(state.token)
    )
    mp.command_native_async({
        name = "subprocess",
        playback_only = false,
        capture_stdout = true,
        args = {
            opts.python_bin,
            "-c",
            "import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=1.5).read()",
            url,
        },
    }, function(success, res)
        cb(success and res and res.status == 0)
    end)
end

local function attach_overtone_track(state)
    local media_path = get_media_path()
    if not media_path then
        osd("Overtone: no active media file")
        return
    end

    if orig_aid == nil then
        orig_aid = mp.get_property_number("aid") or 1
        orig_stream_idx = detect_current_audio_stream_idx()
    end

    -- Remove previous Overtone track if switching models
    if overtone_aid ~= nil then
        pcall(mp.commandv, "audio-remove", tostring(overtone_aid))
        overtone_aid = nil
    end

    local url = string.format(
        "http://%s:%d/audio?token=%s&path=%s&stream=%d&model=%s",
        state.host or "127.0.0.1",
        state.port,
        url_encode(state.token),
        url_encode(media_path),
        orig_stream_idx,
        url_encode(opts.model)
    )

    local title = string.format("Overtone (%s, 48 kHz)", opts.model)
    mp.commandv("audio-add", url, "select", title)
    overtone_aid = mp.get_property_number("aid")
    overtone_model_loaded = opts.model
    osd(string.format("Overtone: ON (%s, 48 kHz)", opts.model))
end

local function start_server_and_attach()
    if starting_server then
        osd("Overtone: still starting server...")
        return
    end
    starting_server = true
    osd(string.format("Overtone: loading %s model...", opts.model), 10)

    local sf = get_state_file()
    pcall(os.remove, sf)

    local args = {
        opts.python_bin,
        "-m", "overtone.mpv_server",
        "--model", opts.model,
        "--device", opts.device,
        "--steps", tostring(opts.steps),
        "--idle-timeout", tostring(opts.idle_timeout),
        "--state-file", sf,
    }
    if not opts.fp16 then
        table.insert(args, "--no-fp16")
    end

    mp.command_native_async({
        name = "subprocess",
        playback_only = false,
        detach = true,
        args = args,
    }, function() end)

    local attempts = 0
    if poll_timer then
        poll_timer:kill()
        poll_timer = nil
    end

    poll_timer = mp.add_periodic_timer(0.5, function()
        attempts = attempts + 1
        local state = read_server_state()
        if state then
            poll_timer:kill()
            poll_timer = nil
            starting_server = false
            attach_overtone_track(state)
        elseif attempts >= 120 then
            poll_timer:kill()
            poll_timer = nil
            starting_server = false
            osd("Overtone: failed to start server (check python_bin in overtone.conf)", 5)
        end
    end)
end

local function enable_overtone()
    local state = read_server_state()
    if not state then
        start_server_and_attach()
        return
    end
    ping_server(state, function(ok)
        if ok then
            attach_overtone_track(state)
        else
            start_server_and_attach()
        end
    end)
end

local function toggle_overtone()
    local cur_aid = mp.get_property_number("aid")
    if overtone_aid ~= nil and overtone_model_loaded == opts.model then
        if cur_aid == overtone_aid then
            mp.set_property_number("aid", orig_aid or 1)
            osd("Overtone: OFF (original)")
        else
            mp.set_property_number("aid", overtone_aid)
            osd(string.format("Overtone: ON (%s, 48 kHz)", opts.model))
        end
        return
    end
    enable_overtone()
end

local function toggle_model()
    opts.model = (opts.model == "small") and "base" or "small"
    local cur_aid = mp.get_property_number("aid")
    if overtone_aid ~= nil and cur_aid == overtone_aid then
        osd(string.format("Overtone: switching to %s...", opts.model), 5)
        enable_overtone()
    else
        osd(string.format("Overtone: model set to %s", opts.model))
    end
end

mp.register_event("file-loaded", function()
    orig_aid = nil
    orig_stream_idx = 0
    overtone_aid = nil
    overtone_model_loaded = nil
    if opts.auto_enable then
        enable_overtone()
    end
end)

mp.add_key_binding("Alt+o", "overtone-toggle", toggle_overtone)
mp.add_key_binding("Alt+O", "overtone-switch-model", toggle_model)
