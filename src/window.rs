use std::sync::Arc;
use std::time::Instant;

use winit::{
    application::ApplicationHandler,
    event::{DeviceEvent, DeviceId, ElementState, MouseScrollDelta, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{CursorGrabMode, Window, WindowAttributes, WindowId},
};

/// Callbacks for a windowed app, decoupled from winit's event loop plumbing.
///
/// The window is handed to the handler as an `Arc<Window>` (rather than a
/// borrowed `&Window`) so the handler can clone it into a `wgpu::Surface<'static>`.
pub trait WindowHandler {
    fn init(&mut self, window: Arc<Window>);
    fn resized(&mut self, width: u32, height: u32);
    /// Called once per frame, right before `redraw`, with the time since the
    /// last frame in seconds. Do frame-rate-independent state updates here
    /// (camera movement, physics, animation) rather than in `redraw`.
    fn update(&mut self, dt: f32);
    fn redraw(&mut self);

    /// A physical key changed state. Fired for every key, including repeats
    /// while held (`pressed` stays `true`).
    fn keyboard_input(&mut self, _key: KeyCode, _pressed: bool) {}
    /// Raw, unaccelerated mouse motion for this frame — not cursor position.
    /// Only fires while the cursor is locked to the window (see below).
    fn mouse_motion(&mut self, _dx: f64, _dy: f64) {}
    /// Positive = scrolled away from the user (e.g. zoom out), matching
    /// winit's line-delta sign convention.
    fn mouse_wheel(&mut self, _delta_y: f32) {}

    /// Return `false` to veto the close and keep the window open.
    fn close_requested(&mut self) -> bool {
        true
    }
}

pub struct WindowConfig {
    pub title: String,
    pub width: u32,
    pub height: u32,
}

impl Default for WindowConfig {
    fn default() -> Self {
        Self {
            title: "splatt-rs".to_string(),
            width: 1280,
            height: 720,
        }
    }
}

/// Owns the winit event loop and window, dispatching events to a `WindowHandler`.
pub struct AppWindow<H: WindowHandler> {
    config: WindowConfig,
    window: Option<Arc<Window>>,
    handler: H,
    last_frame_time: Instant,
    cursor_locked: bool,
}

impl<H: WindowHandler> AppWindow<H> {
    pub fn new(config: WindowConfig, handler: H) -> Self {
        Self {
            config,
            window: None,
            handler,
            last_frame_time: Instant::now(),
            cursor_locked: true,
        }
    }

    pub fn run(mut self) {
        let event_loop = EventLoop::new().expect("failed to create event loop");
        event_loop.set_control_flow(ControlFlow::Poll);
        event_loop
            .run_app(&mut self)
            .expect("event loop terminated with an error");
    }

    fn set_cursor_locked(&mut self, window: &Window, locked: bool) {
        self.cursor_locked = locked;
        if locked {
            let _ = window
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined));
            window.set_cursor_visible(false);
        } else {
            let _ = window.set_cursor_grab(CursorGrabMode::None);
            window.set_cursor_visible(true);
        }
    }
}

impl<H: WindowHandler> ApplicationHandler for AppWindow<H> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let attributes = WindowAttributes::default()
            .with_title(&self.config.title)
            .with_inner_size(winit::dpi::LogicalSize::new(
                self.config.width,
                self.config.height,
            ));
        let window = Arc::new(
            event_loop
                .create_window(attributes)
                .expect("failed to create window"),
        );

        self.set_cursor_locked(&window, true);

        // Give the handler its own clone; the surface it builds from this
        // clone will be `'static` because it owns a reference-counted handle
        // to the window instead of borrowing one.
        self.handler.init(window.clone());
        self.window = Some(window);
        self.last_frame_time = Instant::now();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(window) = self.window.clone() else {
            return;
        };

        match event {
            WindowEvent::CloseRequested => {
                if self.handler.close_requested() {
                    event_loop.exit();
                }
            }
            WindowEvent::Resized(size) => {
                self.handler.resized(size.width, size.height);
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    let pressed = event.state == ElementState::Pressed;

                    if code == KeyCode::Escape && pressed && !event.repeat {
                        let locked = !self.cursor_locked;
                        self.set_cursor_locked(&window, locked);
                    }

                    self.handler.keyboard_input(code, pressed);
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let delta_y = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    // Roughly normalize pixel deltas (trackpads) to "lines".
                    MouseScrollDelta::PixelDelta(pos) => (pos.y / 20.0) as f32,
                };
                self.handler.mouse_wheel(delta_y);
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = (now - self.last_frame_time).as_secs_f32();
                self.last_frame_time = now;

                self.handler.update(dt);
                self.handler.redraw();
                window.request_redraw();
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _event_loop: &ActiveEventLoop, _device_id: DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta } = event {
            if self.cursor_locked {
                self.handler.mouse_motion(delta.0, delta.1);
            }
        }
    }
}