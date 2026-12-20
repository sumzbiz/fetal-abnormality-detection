// The mark: an ultrasound sector with the outline of a fetal head inside it.
export function Logo({ size = 30 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true">
      <rect className="logo-tile" width="32" height="32" rx="8" fill="#0F2342" />
      <path d="M16 6 L27 23 A14 14 0 0 1 5 23 Z" fill="#1769C2" opacity="0.92" />
      <ellipse cx="16" cy="19" rx="6.2" ry="5" fill="none" stroke="#fff" strokeWidth="2" />
      <path d="M16 14.6 V23.4" stroke="#fff" strokeWidth="1.2" opacity="0.7" />
    </svg>
  );
}
