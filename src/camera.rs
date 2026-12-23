//! Windows 7 camera capture through Media Foundation SourceReader.
//! Port of upstream capture/mf_camera.cpp (RGB32 output, latest-frame semantics
//! come from the caller reading synchronously).
#![cfg(windows)]

use windows::core::Interface;
use windows::Win32::Foundation::BOOL;
use windows::Win32::Media::MediaFoundation::*;
use windows::Win32::System::Com::*;

use crate::vision::Frame;

fn hr(e: windows::core::Error) -> String {
    format!("{e}")
}

fn startup() -> Result<(), String> {
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        MFStartup(MF_VERSION, 0).map_err(hr)
    }
}

/// Number of capture devices on this PC.
pub fn enumerate_count() -> Result<usize, String> {
    startup()?;
    unsafe {
        let mut attr: Option<IMFAttributes> = None;
        MFCreateAttributes(&mut attr, 1).map_err(hr)?;
        let attr = attr.ok_or("attributes")?;
        attr.SetGUID(
            &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE,
            &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID,
        )
        .map_err(hr)?;
        let mut devices: *mut Option<IMFActivate> = std::ptr::null_mut();
        let mut count: u32 = 0;
        MFEnumDeviceSources(&attr, &mut devices, &mut count).map_err(hr)?;
        if !devices.is_null() {
            CoTaskMemFree(Some(devices as *const core::ffi::c_void));
        }
        Ok(count as usize)
    }
}

pub struct Camera {
    reader: IMFSourceReader,
    width: i32,
    height: i32,
    stride: i32,
    counter: u64,
}

impl Camera {
    pub fn open(index: usize) -> Result<Self, String> {
        startup()?;
        unsafe {
            let mut attr: Option<IMFAttributes> = None;
            MFCreateAttributes(&mut attr, 1).map_err(hr)?;
            let attr = attr.ok_or("attributes")?;
            attr.SetGUID(
                &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE,
                &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID,
            )
            .map_err(hr)?;
            let mut devices: *mut Option<IMFActivate> = std::ptr::null_mut();
            let mut count: u32 = 0;
            MFEnumDeviceSources(&attr, &mut devices, &mut count).map_err(hr)?;
            if devices.is_null() || count == 0 {
                return Err("No camera found".into());
            }
            let list = std::slice::from_raw_parts(devices, count as usize);
            let dev = list
                .get(index)
                .and_then(|d| d.clone())
                .ok_or_else(|| format!("Camera #{index} not found (found {count})"))?;
            CoTaskMemFree(Some(devices as *const core::ffi::c_void));

            let source: IMFMediaSource = dev.ActivateObject().map_err(hr)?;
            let mut sattr: Option<IMFAttributes> = None;
            MFCreateAttributes(&mut sattr, 2).map_err(hr)?;
            let sattr = sattr.ok_or("attributes")?;
            sattr.SetUINT32(&MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, 1).map_err(hr)?;
            sattr.SetUINT32(&MF_LOW_LATENCY, 1).map_err(hr)?;
            let reader = MFCreateSourceReaderFromMediaSource(&source, &sattr).map_err(hr)?;
            let stream = MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32;

            let out_type = MFCreateMediaType().map_err(hr)?;
            out_type.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video).map_err(hr)?;
            out_type.SetGUID(&MF_MT_SUBTYPE, &MFVideoFormat_RGB32).map_err(hr)?;
            reader.SetCurrentMediaType(stream, None, &out_type).map_err(hr)?;

            let cur = reader.GetCurrentMediaType(stream).map_err(hr)?;
            let size = cur.GetUINT64(&MF_MT_FRAME_SIZE).map_err(hr)?;
            let width = (size >> 32) as i32;
            let height = (size & 0xffff_ffff) as i32;
            if width <= 0 || height <= 0 {
                return Err("camera reported an invalid frame size".into());
            }
            let stride = cur.GetUINT32(&MF_MT_DEFAULT_STRIDE).map(|s| s as i32).unwrap_or(width * 4);
            reader.SetStreamSelection(MF_SOURCE_READER_ALL_STREAMS.0 as u32, BOOL(0)).map_err(hr)?;
            reader.SetStreamSelection(stream, BOOL(1)).map_err(hr)?;
            Ok(Self { reader, width, height, stride, counter: 0 })
        }
    }

    pub fn width(&self) -> i32 { self.width }
    pub fn height(&self) -> i32 { self.height }

    /// Blocks until the next frame arrives.
    pub fn read(&mut self) -> Result<Frame, String> {
        unsafe {
            let stream = MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32;
            loop {
                let mut flags: u32 = 0;
                let mut ts: i64 = 0;
                let mut sample: Option<IMFSample> = None;
                self.reader
                    .ReadSample(stream, 0, None, Some(&mut flags), Some(&mut ts), Some(&mut sample))
                    .map_err(hr)?;
                if flags & (MF_SOURCE_READERF_ENDOFSTREAM.0 as u32) != 0
                    || flags & (MF_SOURCE_READERF_ERROR.0 as u32) != 0
                {
                    return Err("The camera stopped delivering frames".into());
                }
                let Some(sample) = sample else { continue };
                let buf = sample.ConvertToContiguousBuffer().map_err(hr)?;
                let mut out = Frame::new(self.width, self.height);
                let row = (self.width * 4) as usize;
                let mut copied = false;
                if let Ok(buf2d) = buf.cast::<IMF2DBuffer>() {
                    let mut scan0: *mut u8 = std::ptr::null_mut();
                    let mut pitch: i32 = 0;
                    if buf2d.Lock2D(&mut scan0, &mut pitch).is_ok() {
                        for y in 0..self.height as usize {
                            let src = scan0.offset((y as isize) * (pitch as isize));
                            std::ptr::copy_nonoverlapping(src, out.bgra.as_mut_ptr().add(y * row), row);
                        }
                        let _ = buf2d.Unlock2D();
                        copied = true;
                    }
                }
                if !copied {
                    let mut data: *mut u8 = std::ptr::null_mut();
                    if buf.Lock(&mut data, None, None).is_ok() {
                        let p = if self.stride != 0 { self.stride } else { self.width * 4 };
                        let first = if p < 0 {
                            data.offset((self.height as isize - 1) * (-p as isize))
                        } else {
                            data
                        };
                        for y in 0..self.height as usize {
                            let src = first.offset((y as isize) * (p as isize));
                            std::ptr::copy_nonoverlapping(src, out.bgra.as_mut_ptr().add(y * row), row);
                        }
                        let _ = buf.Unlock();
                    }
                }
                out.arrival_us = crate::now_us();
                out.index = self.counter;
                self.counter += 1;
                return Ok(out);
            }
        }
    }
}
