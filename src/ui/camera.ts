export class OrbitCamera {
  public yaw = 0.28;
  public pitch = 0.16;
  public distance = 4.55;
  public target: [number, number, number] = [0, -0.04, 0];

  private targetYaw = 0.28;
  private targetPitch = 0.16;
  private targetDistance = 4.55;

  private isDragging = false;
  private lastX = 0;
  private lastY = 0;
  public isMoving = false;
  private onInteract?: () => void;

  constructor(canvas: HTMLCanvasElement, onInteract?: () => void) {
    this.onInteract = onInteract;
    canvas.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      this.isDragging = true;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      canvas.setPointerCapture(e.pointerId);
      this.onInteract?.();
    });

    canvas.addEventListener('pointermove', (e) => {
      if (!this.isDragging) return;
      const dx = e.clientX - this.lastX;
      const dy = e.clientY - this.lastY;
      this.lastX = e.clientX;
      this.lastY = e.clientY;

      this.targetYaw -= dx * 0.0065;
      this.targetPitch = Math.max(-0.22, Math.min(1.18, this.targetPitch + dy * 0.0065));
      this.onInteract?.();
    });

    const endDrag = () => {
      this.isDragging = false;
    };
    canvas.addEventListener('pointerup', endDrag);
    canvas.addEventListener('pointercancel', endDrag);

    canvas.addEventListener(
      'wheel',
      (e) => {
        e.preventDefault();
        this.targetDistance = Math.max(2.1, Math.min(8.0, this.targetDistance + e.deltaY * 0.003));
        this.onInteract?.();
      },
      { passive: false }
    );
  }

  public update(): boolean {
    const eps = 1e-4;
    const prevYaw = this.yaw;
    const prevPitch = this.pitch;
    const prevDist = this.distance;

    this.yaw += (this.targetYaw - this.yaw) * 0.16;
    this.pitch += (this.targetPitch - this.pitch) * 0.16;
    this.distance += (this.targetDistance - this.distance) * 0.16;

    const moved =
      this.isDragging ||
      Math.abs(this.yaw - prevYaw) > eps ||
      Math.abs(this.pitch - prevPitch) > eps ||
      Math.abs(this.distance - prevDist) > eps;

    this.isMoving = moved;
    return moved;
  }

  public getBasis(): {
    pos: [number, number, number];
    forward: [number, number, number];
    right: [number, number, number];
    up: [number, number, number];
  } {
    const cp = Math.cos(this.pitch);
    const sp = Math.sin(this.pitch);
    const cy = Math.cos(this.yaw);
    const sy = Math.sin(this.yaw);

    const pos: [number, number, number] = [
      this.target[0] + this.distance * cp * sy,
      this.target[1] + this.distance * sp,
      this.target[2] + this.distance * cp * cy,
    ];

    // Forward = normalize(target - pos)
    const fx = this.target[0] - pos[0];
    const fy = this.target[1] - pos[1];
    const fz = this.target[2] - pos[2];
    const fl = Math.hypot(fx, fy, fz);
    const forward: [number, number, number] = [fx / fl, fy / fl, fz / fl];

    // Right = normalize(cross(forward, worldUp))
    const rx = -forward[2];
    const ry = 0;
    const rz = forward[0];
    const rl = Math.hypot(rx, ry, rz) || 1;
    const right: [number, number, number] = [rx / rl, ry / rl, rz / rl];

    // Up = cross(right, forward)
    const up: [number, number, number] = [
      right[1] * forward[2] - right[2] * forward[1],
      right[2] * forward[0] - right[0] * forward[2],
      right[0] * forward[1] - right[1] * forward[0],
    ];

    return { pos, forward, right, up };
  }
}
