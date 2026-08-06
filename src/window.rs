use std::sync::Arc;

use winit::{
    application::ApplicationHandler,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    window::{Window, WindowAttributes, WindowId},
};

/// Callbacks for a windowed app, decoupled from winit's event loop plumbing.
///
/// The window is handed to the handler as an `Arc<Window>` (rather than a
/// borrowed `&Window`) so the handler can clone it into a `wgpu::Surface<'static>`.
/// wgpu's `Surface` needs to either borrow the window for its whole lifetime or
/// own a clone of it; since the surface has to live inside `App` across many
/// event-loop callbacks, a borrowed reference can't satisfy the borrow checker
/// here, but an owned `Arc` clone can.
pub trait WindowHandler {
    fn init(&mut self, window: Arc<Window>);
    fn resized(&mut self, width: u32, height: u32);
    fn redraw(&mut self);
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
}

impl<H: WindowHandler> AppWindow<H> {
    pub fn new(config: WindowConfig, handler: H) -> Self {
        Self {
            config,
            window: None,
            handler,
        }
    }

    pub fn run(mut self) {
        let event_loop = EventLoop::new().expect("failed to create event loop");
        event_loop.set_control_flow(ControlFlow::Poll);
        event_loop
            .run_app(&mut self)
            .expect("event loop terminated with an error");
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

        // Give the handler its own clone; the surface it builds from this
        // clone will be `'static` because it owns a reference-counted handle
        // to the window instead of borrowing one.
        self.handler.init(window.clone());
        self.window = Some(window);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(window) = &self.window else { return };

        match event {
            WindowEvent::CloseRequested => {
                if self.handler.close_requested() {
                    event_loop.exit();
                }
            }
            WindowEvent::Resized(size) => {
                self.handler.resized(size.width, size.height);
            }
            WindowEvent::RedrawRequested => {
                self.handler.redraw();
                window.request_redraw();
            }
            _ => {}
        }
    }
}