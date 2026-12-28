//! Zero-dependency Streaming Disk Reader for Multi-Gigabyte Training Corpora.
//!
//! Reads arbitrarily large UTF-8 text or raw byte files in bounded, newline-aligned
//! macro-chunks (e.g. `4 MB` – `8 MB` at a time), keeping data RAM strictly O(1)
//! regardless of whether the corpus is 10 MB, 1 GB, or 100 GB.

use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::{Path, PathBuf};

pub struct DiskChunkStreamer {
    path: PathBuf,
    chunk_bytes: usize,
    max_total_bytes: Option<u64>,
    file_len: u64,
}

impl DiskChunkStreamer {
    pub fn new<P: AsRef<Path>>(
        path: P,
        chunk_bytes: usize,
        max_total_bytes: Option<u64>,
    ) -> io::Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let meta = std::fs::metadata(&path_buf)?;
        let file_len = meta.len();
        if file_len < 2 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Dataset {} is too short ({} bytes)", path_buf.display(), file_len),
            ));
        }
        Ok(Self {
            path: path_buf,
            chunk_bytes: chunk_bytes.max(64 * 1024),
            max_total_bytes,
            file_len,
        })
    }

    pub fn effective_bytes(&self) -> u64 {
        match self.max_total_bytes {
            Some(limit) => self.file_len.min(limit),
            None => self.file_len,
        }
    }

    /// Streams one full pass over the file, invoking `on_chunk(chunk_slice)` for each
    /// bounded, newline-aligned chunk (preserving leftover partial lines across chunks).
    pub fn for_each_chunk<F>(&self, mut on_chunk: F) -> io::Result<u64>
    where
        F: FnMut(&[u8]),
    {
        let file = File::open(&self.path)?;
        let mut reader = BufReader::with_capacity(1024 * 1024, file);
        let limit = self.effective_bytes();

        let mut buf: Vec<u8> = Vec::with_capacity(self.chunk_bytes + 4096);
        let mut read_buf = vec![0u8; self.chunk_bytes];
        let mut total_read: u64 = 0;
        let mut total_emitted: u64 = 0;

        while total_read < limit {
            let remaining = (limit - total_read) as usize;
            let to_read = remaining.min(self.chunk_bytes);
            let n = reader.read(&mut read_buf[..to_read])?;
            if n == 0 {
                break;
            }
            total_read += n as u64;
            buf.extend_from_slice(&read_buf[..n]);

            // If more data remains, split cleanly on the last newline to avoid cutting lines/UTF-8
            if total_read < limit {
                if let Some(nl) = buf.iter().rposition(|&b| b == b'\n') {
                    let cut = nl + 1;
                    if cut >= 2 {
                        on_chunk(&buf[..cut]);
                        total_emitted += cut as u64;
                        buf.drain(..cut);
                    }
                    continue;
                }
            }

            if buf.len() >= 2 {
                on_chunk(&buf);
                total_emitted += buf.len() as u64;
                buf.clear();
            }
        }

        if buf.len() >= 2 {
            on_chunk(&buf);
            total_emitted += buf.len() as u64;
        }

        Ok(total_emitted)
    }
}
