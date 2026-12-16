import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { inspectionFixture } from '../test/fixtures'
import { InspectionViewer } from './inspection'

describe('Inspection viewer', () => {
  it('changes the heatmap opacity and has independent source and mask views', () => {
    render(<InspectionViewer record={inspectionFixture} />)
    const range = screen.getByRole('slider', { name: 'Heatmap opacity' })
    const heatmap = screen.getByRole('img', { name: 'Anomaly heatmap overlay' })
    expect(heatmap).toHaveStyle({ opacity: '0.45' })
    fireEvent.change(range, { target: { value: '70' } })
    expect(heatmap).toHaveStyle({ opacity: '0.7' })
    fireEvent.click(screen.getByRole('button', { name: 'Mask' }))
    expect(screen.getByRole('img', { name: 'Anomaly mask' })).toHaveAttribute('src', inspectionFixture.files.mask)
    expect(screen.queryByRole('slider')).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Original' }))
    expect(screen.getByRole('img', { name: 'Original PCB' })).toBeInTheDocument()
  })
})
