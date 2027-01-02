//! Minimal zero-dependency OpenAI-compatible HTTP server (`bitlm serve`).
//! Supports `GET /health`, `GET /v1/models`, and `POST /v1/chat/completions` (both JSON & SSE streaming).

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};

use crate::bitnet::BitNetV7;
use crate::bitnet_gpu::BitNetV7Accel;
use crate::rng::XorShift64;
use crate::sampler::SamplingConfig;
use crate::zero_wht_gpu::ComputeDevice;

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && b[i].is_ascii_whitespace() {
        i += 1;
    }
    i
}

fn parse_json_string(b: &[u8], mut i: usize) -> Option<(String, usize)> {
    i = skip_ws(b, i);
    if i >= b.len() || b[i] != b'"' {
        return None;
    }
    i += 1;
    let mut out = Vec::new();
    while i < b.len() {
        let c = b[i];
        if c == b'"' {
            return Some((String::from_utf8_lossy(&out).into_owned(), i + 1));
        }
        if c == b'\\' && i + 1 < b.len() {
            i += 1;
            match b[i] {
                b'"' => out.push(b'"'),
                b'\\' => out.push(b'\\'),
                b'/' => out.push(b'/'),
                b'n' => out.push(b'\n'),
                b'r' => out.push(b'\r'),
                b't' => out.push(b'\t'),
                b'u' if i + 4 < b.len() => {
                    if let Ok(hex) = std::str::from_utf8(&b[i + 1..i + 5]) {
                        if let Ok(code) = u32::from_str_radix(hex, 16) {
                            if let Some(ch) = char::from_u32(code) {
                                let mut buf = [0u8; 4];
                                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                            }
                        }
                    }
                    i += 4;
                }
                other => out.push(other),
            }
        } else {
            out.push(c);
        }
        i += 1;
    }
    None
}

fn extract_json_bool(body: &str, key: &str) -> Option<bool> {
    let pat = format!("\"{key}\"");
    let pos = body.find(&pat)?;
    let rest = body[pos + pat.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

fn extract_json_f32(body: &str, key: &str) -> Option<f32> {
    let pat = format!("\"{key}\"");
    let pos = body.find(&pat)?;
    let rest = body[pos + pat.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let end = rest
        .find(|c: char| !c.is_ascii_digit() && c != '.' && c != '-' && c != '+' && c != 'e' && c != 'E')
        .unwrap_or(rest.len());
    rest[..end].parse::<f32>().ok()
}

fn extract_messages(body: &str) -> Vec<(String, String)> {
    let mut msgs = Vec::new();
    let Some(mpos) = body.find("\"messages\"") else {
        return msgs;
    };
    let b = body.as_bytes();
    let mut i = mpos + "\"messages\"".len();
    while i < b.len() && b[i] != b'[' {
        i += 1;
    }
    if i >= b.len() {
        return msgs;
    }
    i += 1; // skip '['
    let mut depth = 1i32;
    while i < b.len() && depth > 0 {
        i = skip_ws(b, i);
        if i >= b.len() {
            break;
        }
        if b[i] == b']' {
            break;
        }
        if b[i] == b'{' {
            let obj_start = i;
            let mut obj_depth = 1i32;
            let mut in_str = false;
            i += 1;
            while i < b.len() && obj_depth > 0 {
                if in_str {
                    if b[i] == b'\\' {
                        i += 1;
                    } else if b[i] == b'"' {
                        in_str = false;
                    }
                } else {
                    match b[i] {
                        b'"' => in_str = true,
                        b'{' => obj_depth += 1,
                        b'}' => obj_depth -= 1,
                        _ => {}
                    }
                }
                i += 1;
            }
            let obj_str = &body[obj_start..i];
            let mut role = String::from("user");
            let mut content = String::new();
            if let Some(rp) = obj_str.find("\"role\"") {
                if let Some(colon) = obj_str[rp + 6..].find(':') {
                    if let Some((r, _)) = parse_json_string(obj_str.as_bytes(), rp + 6 + colon + 1) {
                        role = r;
                    }
                }
            }
            if let Some(cp) = obj_str.find("\"content\"") {
                if let Some(colon) = obj_str[cp + 9..].find(':') {
                    if let Some((c, _)) = parse_json_string(obj_str.as_bytes(), cp + 9 + colon + 1) {
                        content = c;
                    }
                }
            }
            if !content.is_empty() {
                msgs.push((role, content));
            }
        } else {
            if b[i] == b'[' {
                depth += 1;
            } else if b[i] == b']' {
                depth -= 1;
            }
            i += 1;
        }
    }
    msgs
}

fn format_chatml(messages: &[(String, String)], no_think: bool) -> String {
    let mut out = String::new();
    for (role, content) in messages {
        out.push_str("<|im_start|>");
        out.push_str(role);
        out.push('\n');
        out.push_str(content);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    if no_think {
        out.push_str("<think>\n\n</think>\n\n");
    }
    out
}

fn write_http_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}; charset=utf-8\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

pub fn run_serve(
    load_path: &str,
    host: &str,
    port: u16,
    req_device: ComputeDevice,
    gpu_layers: Option<usize>,
    threads: usize,
    no_think: bool,
) {
    let model = BitNetV7::load_packed(load_path).unwrap_or_else(|e| {
        eprintln!("Failed to load v7 checkpoint {load_path}: {e}");
        std::process::exit(1);
    });
    let mut gpu_accel = BitNetV7Accel::try_new_with_layers(&model, req_device, gpu_layers, threads)
        .unwrap_or_else(|e| {
            eprintln!("Failed to initialize GPU backend ({}): {e}", req_device.label());
            std::process::exit(1);
        });
    let mut rng = XorShift64::new(2027);

    let backend_str = if let Some(ref g) = gpu_accel {
        g.label()
    } else {
        format!("CPU AVX2/NEON ({threads}T)")
    };

    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr).unwrap_or_else(|e| {
        eprintln!("Failed to bind {addr}: {e}");
        std::process::exit(1);
    });
    println!("=== BitLM OpenAI-Compatible Server ===");
    println!("Model   : {load_path} (V={}, d={}, L={})", model.cfg.vocab_size, model.cfg.d_model, model.cfg.n_layers);
    println!("Backend : {backend_str}");
    println!("Listen  : http://{addr}/v1/chat/completions");

    for incoming in listener.incoming() {
        let Ok(mut stream) = incoming else { continue };
        let mut reader = BufReader::new(stream.try_clone().unwrap());

        let mut req_line = String::new();
        if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
            continue;
        }
        let parts: Vec<&str> = req_line.split_whitespace().collect();
        let method = parts.first().copied().unwrap_or("");
        let path = parts.get(1).copied().unwrap_or("");

        let mut content_len = 0usize;
        loop {
            let mut hdr = String::new();
            if reader.read_line(&mut hdr).unwrap_or(0) == 0 || hdr == "\r\n" || hdr == "\n" {
                break;
            }
            if let Some((k, v)) = hdr.split_once(':') {
                if k.trim().eq_ignore_ascii_case("content-length") {
                    content_len = v.trim().parse().unwrap_or(0);
                }
            }
        }

        let mut body_buf = vec![0u8; content_len];
        if content_len > 0 && reader.read_exact(&mut body_buf).is_err() {
            continue;
        }
        let body = String::from_utf8_lossy(&body_buf);

        if method == "OPTIONS" {
            write_http_response(&mut stream, "204 No Content", "text/plain", "");
            continue;
        }
        if method == "GET" && path == "/health" {
            write_http_response(&mut stream, "200 OK", "application/json", "{\"status\":\"ok\"}");
            continue;
        }
        if method == "GET" && path == "/v1/models" {
            write_http_response(
                &mut stream,
                "200 OK",
                "application/json",
                "{\"object\":\"list\",\"data\":[{\"id\":\"bitlm\",\"object\":\"model\",\"owned_by\":\"bitlm\"}]}",
            );
            continue;
        }
        if method != "POST" || !path.starts_with("/v1/chat/completions") {
            write_http_response(&mut stream, "404 Not Found", "application/json", "{\"error\":\"not_found\"}");
            continue;
        }

        let messages = extract_messages(&body);
        if messages.is_empty() {
            write_http_response(&mut stream, "400 Bad Request", "application/json", "{\"error\":\"missing_messages\"}");
            continue;
        }
        let prompt = format_chatml(&messages, no_think);
        let max_tokens = extract_json_f32(&body, "max_tokens")
            .map(|v| (v as usize).clamp(1, 2048))
            .unwrap_or(256);
        let temp = extract_json_f32(&body, "temperature").unwrap_or(0.2);
        let top_p = extract_json_f32(&body, "top_p").unwrap_or(0.9);
        let rep_penalty = extract_json_f32(&body, "repetition_penalty").unwrap_or(1.15);
        let do_stream = extract_json_bool(&body, "stream").unwrap_or(false);

        let scfg = SamplingConfig {
            temperature: temp,
            top_k: 20,
            top_p,
            rep_penalty,
            seed: 42,
        };

        if let Some(ref mut g) = gpu_accel {
            g.clear_kv();
        }

        if do_stream {
            let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
            if stream.write_all(hdr.as_bytes()).is_err() {
                continue;
            }
            let _ = stream.flush();
            let emit = |bytes: &[u8]| {
                let s = String::from_utf8_lossy(bytes);
                let chunk = format!(
                    "data: {{\"id\":\"chatcmpl-bitlm\",\"object\":\"chat.completion.chunk\",\"model\":\"bitlm\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                    json_escape(&s)
                );
                let _ = stream.write_all(chunk.as_bytes());
                let _ = stream.flush();
            };
            if let Some(ref mut g) = gpu_accel {
                g.generate_stream(&model, prompt.as_bytes(), max_tokens, &scfg, &mut rng, emit);
            } else {
                model.generate_stream(prompt.as_bytes(), max_tokens, &scfg, &mut rng, threads, emit);
            }
            let done = "data: {\"id\":\"chatcmpl-bitlm\",\"object\":\"chat.completion.chunk\",\"model\":\"bitlm\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
            let _ = stream.write_all(done.as_bytes());
            let _ = stream.flush();
        } else {
            let mut reply = Vec::new();
            let collect = |bytes: &[u8]| reply.extend_from_slice(bytes);
            if let Some(ref mut g) = gpu_accel {
                g.generate_stream(&model, prompt.as_bytes(), max_tokens, &scfg, &mut rng, collect);
            } else {
                model.generate_stream(prompt.as_bytes(), max_tokens, &scfg, &mut rng, threads, collect);
            }
            let reply_str = String::from_utf8_lossy(&reply);
            let json_resp = format!(
                "{{\"id\":\"chatcmpl-bitlm\",\"object\":\"chat.completion\",\"model\":\"bitlm\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"stop\"}}]}}",
                json_escape(&reply_str)
            );
            write_http_response(&mut stream, "200 OK", "application/json", &json_resp);
        }
    }
}
