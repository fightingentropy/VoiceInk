import SwiftUI

// MARK: - Palette

enum MonochromeStyle {
    // Semantic colors keep the monochrome identity while inheriting native
    // vibrancy, contrast, and inactive-window behavior from AppKit.
    static let canvas = Color(nsColor: .windowBackgroundColor)
    static let subtleFill = Color.primary.opacity(0.045)
    static let raisedFill = Color.primary.opacity(0.075)
    static let selectedFill = Color.primary.opacity(0.12)
    static let hairline = Color.primary.opacity(0.10)
    static let primaryText = Color.primary
    static let secondaryText = Color.secondary
    static let tertiaryText = Color.primary.opacity(0.4)

    // Surfaces
    static let cardFill = Color.primary.opacity(0.05)
    static let cardStroke = Color.primary.opacity(0.085)
    static let selectedCardFill = Color.primary.opacity(0.09)
    static let selectedCardStroke = Color.primary.opacity(0.32)
    static let insetFill = Color.primary.opacity(0.04)
    static let fieldFill = Color.primary.opacity(0.06)
    static let tileFill = Color.primary.opacity(0.08)
}

// MARK: - Spacing & shape

enum Spacing {
    static let xxs: CGFloat = 4
    static let xs: CGFloat = 6
    static let s: CGFloat = 8
    static let m: CGFloat = 12
    static let l: CGFloat = 16
    static let xl: CGFloat = 20
    static let xxl: CGFloat = 28
    /// Vertical gap between the sections of a page.
    static let section: CGFloat = 32
    static let pageHorizontal: CGFloat = 40
    static let pageTop: CGFloat = 44
    static let pageBottom: CGFloat = 48
    static let pageMaxWidth: CGFloat = 840
    /// Horizontal inset of content inside a card.
    static let card: CGFloat = 20
    static let rowMinHeight: CGFloat = 58
    static let subRowMinHeight: CGFloat = 44
    /// Leading inset that lines dividers and nested rows up with row titles
    /// that sit next to an `IconTile`.
    static let iconRowInset: CGFloat = iconTile + 14
    static let iconTile: CGFloat = 30
}

enum Radius {
    static let card: CGFloat = 18
    static let control: CGFloat = 10
}

// MARK: - Type scale

extension Font {
    static let pageTitle = Font.system(size: 30, weight: .bold, design: .rounded)
    static let pageSubtitle = Font.system(size: 15)
    static let sectionTitle = Font.system(size: 15, weight: .semibold)
    static let cardTitle = Font.system(size: 17, weight: .semibold)
    static let rowTitle = Font.system(size: 15)
    static let rowTitleEmphasized = Font.system(size: 15, weight: .semibold)
    static let subRowTitle = Font.system(size: 14)
    static let rowDetail = Font.system(size: 13)
    static let metaLabel = Font.system(size: 12.5, weight: .medium)
    static let badgeLabel = Font.system(size: 12, weight: .semibold)
}

// MARK: - Page scaffolding

struct PageHeader: View {
    let title: String
    let subtitle: String

    var body: some View {
        VStack(alignment: .leading, spacing: Spacing.xs) {
            Text(title)
                .font(.pageTitle)
                .foregroundStyle(.primary)

            Text(subtitle)
                .font(.pageSubtitle)
                .foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

/// The shared column every main-window page sits in: large title, generous
/// margins, and a readable maximum width.
struct AppPage<Content: View>: View {
    let title: String
    let subtitle: String
    var scrolls: Bool = true
    @ViewBuilder let content: () -> Content

    var body: some View {
        if scrolls {
            ScrollView {
                column
            }
        } else {
            column
        }
    }

    private var column: some View {
        VStack(alignment: .leading, spacing: Spacing.section) {
            PageHeader(title: title, subtitle: subtitle)
            content()
        }
        .padding(.horizontal, Spacing.pageHorizontal)
        .padding(.top, Spacing.pageTop)
        .padding(.bottom, Spacing.pageBottom)
        .frame(maxWidth: Spacing.pageMaxWidth, maxHeight: scrolls ? nil : .infinity, alignment: .topLeading)
        .frame(maxWidth: .infinity, maxHeight: scrolls ? nil : .infinity, alignment: .top)
    }
}

struct SectionHeader<Accessory: View>: View {
    let title: String
    var subtitle: String?
    @ViewBuilder var accessory: () -> Accessory

    var body: some View {
        HStack(alignment: .center, spacing: Spacing.m) {
            VStack(alignment: .leading, spacing: 3) {
                Text(title)
                    .font(.sectionTitle)
                    .foregroundStyle(.secondary)

                if let subtitle {
                    Text(subtitle)
                        .font(.rowDetail)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }

            Spacer(minLength: Spacing.m)

            accessory()
        }
        .padding(.horizontal, Spacing.xxs)
    }
}

extension SectionHeader where Accessory == EmptyView {
    init(_ title: String, subtitle: String? = nil) {
        self.init(title: title, subtitle: subtitle, accessory: { EmptyView() })
    }
}

/// A titled group of rows on a single card.
struct SettingsSection<Content: View, Accessory: View>: View {
    let title: String?
    var subtitle: String?
    var footer: String?
    @ViewBuilder var accessory: () -> Accessory
    @ViewBuilder var content: () -> Content

    var body: some View {
        VStack(alignment: .leading, spacing: Spacing.m) {
            if let title {
                SectionHeader(title: title, subtitle: subtitle, accessory: accessory)
            }

            VStack(alignment: .leading, spacing: 0) {
                content()
            }
            .padding(.horizontal, Spacing.card)
            .frame(maxWidth: .infinity, alignment: .leading)
            .surfaceCard()

            if let footer {
                Text(footer)
                    .font(.rowDetail)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.horizontal, Spacing.xxs)
            }
        }
    }
}

extension SettingsSection where Accessory == EmptyView {
    init(
        _ title: String?,
        subtitle: String? = nil,
        footer: String? = nil,
        @ViewBuilder content: @escaping () -> Content
    ) {
        self.init(title: title, subtitle: subtitle, footer: footer, accessory: { EmptyView() }, content: content)
    }
}

// MARK: - Rows

struct IconTile: View {
    static let defaultSize: CGFloat = Spacing.iconTile

    let systemName: String
    var size: CGFloat = IconTile.defaultSize
    var isProminent = false

    var body: some View {
        Image(systemName: systemName)
            .font(.system(size: size * 0.48, weight: .medium))
            .symbolRenderingMode(.monochrome)
            .foregroundStyle(isProminent ? Color.primary : Color.primary.opacity(0.78))
            .frame(width: size, height: size)
            .background(
                RoundedRectangle(cornerRadius: size * 0.28, style: .continuous)
                    .fill(isProminent ? Color.primary.opacity(0.16) : MonochromeStyle.tileFill)
            )
            .accessibilityHidden(true)
    }
}

/// Title + optional description on the left, a control on the right.
struct SettingsRow<Trailing: View>: View {
    var icon: String?
    let title: String
    var subtitle: String?
    var infoMessage: String?
    @ViewBuilder var trailing: () -> Trailing

    var body: some View {
        HStack(spacing: 14) {
            if let icon {
                IconTile(systemName: icon)
            }

            RowLabel(title: title, subtitle: subtitle, infoMessage: infoMessage)

            Spacer(minLength: Spacing.l)

            trailing()
        }
        .padding(.vertical, Spacing.m)
        .frame(minHeight: Spacing.rowMinHeight)
    }
}

extension SettingsRow where Trailing == EmptyView {
    init(icon: String? = nil, title: String, subtitle: String? = nil, infoMessage: String? = nil) {
        self.init(icon: icon, title: title, subtitle: subtitle, infoMessage: infoMessage, trailing: { EmptyView() })
    }
}

struct RowLabel: View {
    let title: String
    var subtitle: String?
    var infoMessage: String?
    var titleFont: Font = .rowTitle

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 2) {
                Text(title)
                    .font(titleFont)
                    .foregroundStyle(.primary)

                if let infoMessage {
                    InfoTip(infoMessage)
                }
            }

            if let subtitle {
                Text(subtitle)
                    .font(.rowDetail)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }
}

struct SettingsToggleRow: View {
    var icon: String?
    let title: String
    var subtitle: String?
    var infoMessage: String?
    @Binding var isOn: Bool

    var body: some View {
        SettingsRow(icon: icon, title: title, subtitle: subtitle, infoMessage: infoMessage) {
            Toggle(title, isOn: $isOn)
                .labelsHidden()
                .appSwitch()
        }
    }
}

/// A compact row for options nested under a parent row.
struct SettingsSubRow<Trailing: View>: View {
    let title: String
    @ViewBuilder var trailing: () -> Trailing

    var body: some View {
        HStack(spacing: Spacing.m) {
            Text(title)
                .font(.subRowTitle)
                .foregroundStyle(.primary)

            Spacer(minLength: Spacing.l)

            trailing()
        }
        .frame(minHeight: Spacing.subRowMinHeight)
    }
}

struct MonochromeDivider: View {
    var inset: CGFloat = 0

    var body: some View {
        Rectangle()
            .fill(MonochromeStyle.hairline)
            .frame(height: 0.75)
            .padding(.leading, inset)
    }
}

struct StatusBadge: View {
    enum Style {
        /// Quiet, informational.
        case neutral
        /// Inverted (light on dark) to mark the one thing that is active.
        case prominent
        /// Something is set up and working.
        case positive
    }

    let text: String
    var systemImage: String?
    var style: Style = .neutral

    var body: some View {
        HStack(spacing: 4) {
            if let systemImage {
                Image(systemName: systemImage)
                    .font(.system(size: 9.5, weight: .bold))
            }
            Text(text)
        }
        .font(.badgeLabel)
        .foregroundStyle(foreground)
        .padding(.horizontal, 9)
        .padding(.vertical, 4)
        .background(Capsule().fill(background))
        .fixedSize()
    }

    private var foreground: Color {
        switch style {
        case .neutral: return MonochromeStyle.secondaryText
        case .prominent: return MonochromeStyle.canvas
        case .positive: return MonochromeStyle.primaryText
        }
    }

    private var background: Color {
        switch style {
        case .neutral: return Color.primary.opacity(0.07)
        case .prominent: return Color.primary.opacity(0.92)
        case .positive: return Color.primary.opacity(0.13)
        }
    }
}

// MARK: - Surfaces & controls

extension View {
    func monochromeSurface(
        cornerRadius: CGFloat = 14,
        tint: Color = MonochromeStyle.subtleFill
    ) -> some View {
        let shape = RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
        return self
            .background(tint, in: shape)
            .overlay(shape.stroke(MonochromeStyle.hairline, lineWidth: 0.75))
    }

    /// The standard card surface used across the main window.
    func surfaceCard(isSelected: Bool = false, cornerRadius: CGFloat = Radius.card) -> some View {
        background(CardBackground(isSelected: isSelected, cornerRadius: cornerRadius))
    }

    /// The app's switch look: native switch, accent tint, regular size.
    func appSwitch() -> some View {
        toggleStyle(.switch)
            .controlSize(.regular)
            .tint(.accentColor)
    }

    /// A filled, rounded text field that matches the card surfaces.
    func appTextField() -> some View {
        modifier(AppTextFieldModifier())
    }
}

private struct AppTextFieldModifier: ViewModifier {
    @FocusState private var isFocused: Bool

    func body(content: Content) -> some View {
        let shape = RoundedRectangle(cornerRadius: Radius.control, style: .continuous)
        content
            .textFieldStyle(.plain)
            .font(.rowTitle)
            .focused($isFocused)
            .padding(.horizontal, Spacing.m)
            .padding(.vertical, 9)
            .background(MonochromeStyle.fieldFill, in: shape)
            .overlay(
                shape.strokeBorder(
                    isFocused ? Color.primary.opacity(0.45) : MonochromeStyle.hairline,
                    lineWidth: isFocused ? 1 : 0.75
                )
            )
            .animation(.easeOut(duration: 0.12), value: isFocused)
    }
}

enum ActionButtonSize {
    case small
    case regular
    case large
}

/// Inverted capsule for the main action in a context.
struct PrimaryActionButtonStyle: ButtonStyle {
    var size: ActionButtonSize = .regular

    func makeBody(configuration: Configuration) -> some View {
        ActionButtonBody(configuration: configuration, isPrimary: true, size: size)
    }
}

/// Quiet filled capsule for everything else.
struct SecondaryActionButtonStyle: ButtonStyle {
    var size: ActionButtonSize = .regular

    func makeBody(configuration: Configuration) -> some View {
        ActionButtonBody(configuration: configuration, isPrimary: false, size: size)
    }
}

extension ButtonStyle where Self == PrimaryActionButtonStyle {
    static var primaryAction: PrimaryActionButtonStyle { PrimaryActionButtonStyle() }

    static func primaryAction(size: ActionButtonSize) -> PrimaryActionButtonStyle {
        PrimaryActionButtonStyle(size: size)
    }
}

extension ButtonStyle where Self == SecondaryActionButtonStyle {
    static var secondaryAction: SecondaryActionButtonStyle { SecondaryActionButtonStyle() }

    static func secondaryAction(size: ActionButtonSize) -> SecondaryActionButtonStyle {
        SecondaryActionButtonStyle(size: size)
    }
}

private struct ActionButtonBody: View {
    let configuration: ButtonStyleConfiguration
    let isPrimary: Bool
    let size: ActionButtonSize

    @Environment(\.isEnabled) private var isEnabled
    @State private var isHovered = false

    var body: some View {
        configuration.label
            .font(font)
            .lineLimit(1)
            .foregroundStyle(isPrimary ? MonochromeStyle.canvas : MonochromeStyle.primaryText)
            .padding(.horizontal, horizontalPadding)
            .frame(minHeight: height)
            .background(Capsule().fill(background))
            .overlay(
                Capsule().strokeBorder(isPrimary ? Color.clear : MonochromeStyle.hairline, lineWidth: 0.75)
            )
            .contentShape(Capsule())
            .opacity(isEnabled ? 1 : 0.4)
            .scaleEffect(configuration.isPressed ? 0.97 : 1)
            .animation(.easeOut(duration: 0.12), value: configuration.isPressed)
            .onHover { isHovered = $0 }
    }

    private var background: Color {
        let pressed = configuration.isPressed
        if isPrimary {
            return Color.primary.opacity(pressed ? 0.75 : (isHovered && isEnabled ? 0.86 : 0.94))
        }
        return Color.primary.opacity(pressed ? 0.16 : (isHovered && isEnabled ? 0.12 : 0.085))
    }

    private var font: Font {
        switch size {
        case .small: return .system(size: 12.5, weight: .semibold)
        case .regular: return .system(size: 13.5, weight: .semibold)
        case .large: return .system(size: 16, weight: .semibold)
        }
    }

    private var horizontalPadding: CGFloat {
        switch size {
        case .small: return 12
        case .regular: return 16
        case .large: return 30
        }
    }

    private var height: CGFloat {
        switch size {
        case .small: return 26
        case .regular: return 32
        case .large: return 50
        }
    }
}

/// Borderless icon button with a soft hover/press highlight.
struct MonochromeIconButtonStyle: ButtonStyle {
    var size: CGFloat = 28

    func makeBody(configuration: Configuration) -> some View {
        IconButtonBody(configuration: configuration, size: size)
    }
}

private struct IconButtonBody: View {
    let configuration: ButtonStyleConfiguration
    let size: CGFloat

    @Environment(\.isEnabled) private var isEnabled
    @State private var isHovered = false

    var body: some View {
        configuration.label
            .font(.system(size: 13, weight: .semibold))
            .foregroundStyle(
                configuration.isPressed || (isHovered && isEnabled)
                    ? MonochromeStyle.primaryText
                    : MonochromeStyle.secondaryText
            )
            .frame(width: size, height: size)
            .background(
                RoundedRectangle(cornerRadius: 7, style: .continuous)
                    .fill(
                        configuration.isPressed
                            ? MonochromeStyle.selectedFill
                            : (isHovered && isEnabled ? MonochromeStyle.raisedFill : Color.clear)
                    )
            )
            .contentShape(Rectangle())
            .opacity(isEnabled ? 1 : 0.35)
            .onHover { isHovered = $0 }
    }
}
