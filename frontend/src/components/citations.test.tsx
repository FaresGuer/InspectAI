import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { citationFixture } from '../test/fixtures'
import { Citations } from './citations'

describe('Citations', () => {
  it('shows the original PDF page and lets readers expand the evidence', () => {
    render(<Citations items={[citationFixture]} />)
    expect(screen.getByText('Page 4')).toBeInTheDocument()
    const summary = screen.getByText('Bench manual.pdf').closest('summary')!
    expect(summary.closest('details')).not.toHaveAttribute('open')
    fireEvent.click(summary)
    expect(summary.closest('details')).toHaveAttribute('open')
    expect(screen.getByText('The test connector is J17.')).toBeVisible()
    expect(screen.getByText('Generated fixture')).toBeVisible()
  })
})
