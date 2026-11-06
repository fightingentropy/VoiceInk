import SwiftUI

struct StyleConstants {
    static let cornerRadius: CGFloat = Radius.card
}

/// The single card surface used across the main window. Selection is shown
/// with a brighter fill and a light outline rather than color.
struct CardBackground: View {
    var isSelected: Bool
    var cornerRadius: CGFloat = StyleConstants.cornerRadius

    private var shape: RoundedRectangle {
        RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
    }

    var body: some View {
        shape
            .fill(isSelected ? MonochromeStyle.selectedCardFill : MonochromeStyle.cardFill)
            .overlay(
                shape.strokeBorder(
                    isSelected ? MonochromeStyle.selectedCardStroke : MonochromeStyle.cardStroke,
                    lineWidth: isSelected ? 1 : 0.75
                )
            )
    }
}
