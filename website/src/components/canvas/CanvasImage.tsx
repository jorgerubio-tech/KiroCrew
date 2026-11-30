/**
 * An image shape in world space: the picture, or, when its file cannot be shown,
 * a placeholder at the same size carrying the file name. The shape's `file` is
 * never touched here, so the picture returns as soon as the file does.
 */
import { ImageOff } from 'lucide-react'
import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'

import type { Shape } from './canvasModel'

/** The last path segment of a stored file path. */
const baseName = (file: string) => file.split('/').pop() || file

export default function CanvasImage({ shape: s, src }: { shape: Shape; src: string | undefined }) {
  const { t } = useTranslation()
  const [failed, setFailed] = useState(false)
  useEffect(() => { setFailed(false) }, [src])
  const box = { position: 'absolute' as const, left: s.x, top: s.y, width: s.w, height: s.h }
  const shown = !!src && !failed
  return (
    <div data-shape-id={s.id} data-testid="canvas-shape" data-kind="image" style={box}>
      {shown ? (
        // onError is a load-failure signal, not user interaction.
        // eslint-disable-next-line jsx-a11y/no-noninteractive-element-interactions
        <img src={src} alt={s.alt ?? ''} draggable={false} onError={() => setFailed(true)}
          className="h-full w-full select-none rounded-md" style={{ objectFit: 'fill' }} />
      ) : (
        <div role="img" aria-label={s.alt || baseName(s.file ?? '')} data-testid="canvas-image-missing"
          className="flex h-full w-full flex-col items-center justify-center gap-1 overflow-hidden rounded-md border border-dashed border-border bg-bg-elevated p-2 text-center text-muted">
          <ImageOff size={20} aria-hidden />
          <span className="max-w-full truncate text-xs font-medium text-text">{baseName(s.file ?? '')}</span>
          <span className="text-xs">{t('components.canvas.image_missing')}</span>
        </div>
      )}
    </div>
  )
}
