import SwiftUI

struct AudioInputSettingsView: View {
    @ObservedObject var audioDeviceManager = AudioDeviceManager.shared
    
    var body: some View {
        VStack(alignment: .leading, spacing: Spacing.section) {
            inputModeSection

            switch audioDeviceManager.inputMode {
            case .systemDefault:
                systemDefaultSection
            case .custom:
                customDeviceSection
            case .prioritized:
                prioritizedDevicesSection
            }
        }
    }
    
    private var inputModeSection: some View {
        VStack(alignment: .leading, spacing: Spacing.m) {
            SectionHeader("Input mode", subtitle: "Choose how VoiceInk picks a microphone")
            
            HStack(spacing: Spacing.m) {
                ForEach(AudioInputMode.allCases, id: \.self) { mode in
                    InputModeCard(
                        mode: mode,
                        isSelected: audioDeviceManager.inputMode == mode,
                        action: { audioDeviceManager.selectInputMode(mode) }
                    )
                }
            }
            .fixedSize(horizontal: false, vertical: true)
        }
    }
    
    private var systemDefaultSection: some View {
        SettingsSection("Current device") {
            SettingsRow(
                icon: "mic",
                title: audioDeviceManager.getSystemDefaultDeviceName() ?? "No device available",
                subtitle: "Follows the input selected in System Settings"
            ) {
                ActiveDeviceBadge()
            }
        }
    }

    private var customDeviceSection: some View {
        SettingsSection(
            title: "Available devices",
            accessory: {
                Button(action: { audioDeviceManager.loadAvailableDevices() }) {
                    Label("Refresh", systemImage: "arrow.clockwise")
                }
                .buttonStyle(.secondaryAction(size: .small))
            }
        ) {
            ForEach(Array(audioDeviceManager.availableDevices.enumerated()), id: \.element.id) { index, device in
                if index > 0 {
                    MonochromeDivider(inset: Spacing.iconRowInset)
                }
                DeviceSelectionCard(
                    name: device.name,
                    isSelected: audioDeviceManager.selectedDeviceID == device.id,
                    isActive: audioDeviceManager.getCurrentDevice() == device.id
                ) {
                    audioDeviceManager.selectDevice(id: device.id)
                }
            }
        }
    }
    
    private var prioritizedDevicesSection: some View {
        VStack(alignment: .leading, spacing: Spacing.section) {
            if audioDeviceManager.availableDevices.isEmpty {
                emptyDevicesState
            } else {
                prioritizedDevicesContent
                availableDevicesContent
            }
        }
    }
    
    private var prioritizedDevicesContent: some View {
        SettingsSection(
            "Prioritized devices",
            subtitle: "Devices will be used in order of priority. If a device is unavailable, the next one will be tried. If no prioritized device is available, the built-in microphone will be used."
        ) {
            if audioDeviceManager.prioritizedDevices.isEmpty {
                Text("No prioritized devices")
                    .font(.rowTitle)
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, minHeight: Spacing.rowMinHeight, alignment: .leading)
            } else {
                prioritizedDevicesList
            }
        }
    }
    
    private var availableDevicesContent: some View {
        SettingsSection("Other devices") {
            availableDevicesList
        }
    }
    
    private var emptyDevicesState: some View {
        VStack(spacing: Spacing.l) {
            IconTile(systemName: "mic.slash", size: 48)
            
            VStack(spacing: Spacing.xs) {
                Text("No Audio Devices")
                    .font(.cardTitle)
                Text("Connect an audio input device to get started")
                    .font(.rowDetail)
                    .foregroundStyle(.secondary)
            }
        }
        .frame(maxWidth: .infinity)
        .padding(40)
        .surfaceCard()
    }
    
    private var prioritizedDevicesList: some View {
        let sortedDevices = audioDeviceManager.prioritizedDevices.sorted(by: { $0.priority < $1.priority })
        return ForEach(Array(sortedDevices.enumerated()), id: \.element.id) { index, device in
            if index > 0 {
                MonochromeDivider(inset: Spacing.iconRowInset)
            }
            devicePriorityCard(for: device)
        }
    }
    
    private func devicePriorityCard(for prioritizedDevice: PrioritizedDevice) -> some View {
        let device = audioDeviceManager.availableDevices.first(where: { $0.uid == prioritizedDevice.id })
        return DevicePriorityCard(
            name: prioritizedDevice.name,
            priority: prioritizedDevice.priority,
            isActive: device.map { audioDeviceManager.getCurrentDevice() == $0.id } ?? false,
            isPrioritized: true,
            isAvailable: device != nil,
            canMoveUp: prioritizedDevice.priority > 0,
            canMoveDown: prioritizedDevice.priority < audioDeviceManager.prioritizedDevices.count - 1,
            onTogglePriority: { audioDeviceManager.removePrioritizedDevice(id: prioritizedDevice.id) },
            onMoveUp: { moveDeviceUp(prioritizedDevice) },
            onMoveDown: { moveDeviceDown(prioritizedDevice) }
        )
    }
    
    private var availableDevicesList: some View {
        let unprioritizedDevices = audioDeviceManager.availableDevices.filter { device in
            !audioDeviceManager.prioritizedDevices.contains { $0.id == device.uid }
        }
        
        return Group {
            if unprioritizedDevices.isEmpty {
                Text("No additional devices available")
                    .font(.rowTitle)
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, minHeight: Spacing.rowMinHeight, alignment: .leading)
            } else {
                ForEach(Array(unprioritizedDevices.enumerated()), id: \.element.id) { index, device in
                    if index > 0 {
                        MonochromeDivider(inset: Spacing.iconRowInset)
                    }
                    DevicePriorityCard(
                        name: device.name,
                        priority: nil,
                        isActive: audioDeviceManager.getCurrentDevice() == device.id,
                        isPrioritized: false,
                        isAvailable: true,
                        canMoveUp: false,
                        canMoveDown: false,
                        onTogglePriority: { audioDeviceManager.addPrioritizedDevice(uid: device.uid, name: device.name) },
                        onMoveUp: {},
                        onMoveDown: {}
                    )
                }
            }
        }
    }
    
    private func moveDeviceUp(_ device: PrioritizedDevice) {
        guard device.priority > 0,
              let currentIndex = audioDeviceManager.prioritizedDevices.firstIndex(where: { $0.id == device.id })
        else { return }
        
        var devices = audioDeviceManager.prioritizedDevices
        devices.swapAt(currentIndex, currentIndex - 1)
        updatePriorities(devices)
    }
    
    private func moveDeviceDown(_ device: PrioritizedDevice) {
        guard device.priority < audioDeviceManager.prioritizedDevices.count - 1,
              let currentIndex = audioDeviceManager.prioritizedDevices.firstIndex(where: { $0.id == device.id })
        else { return }
        
        var devices = audioDeviceManager.prioritizedDevices
        devices.swapAt(currentIndex, currentIndex + 1)
        updatePriorities(devices)
    }
    
    private func updatePriorities(_ devices: [PrioritizedDevice]) {
        let updatedDevices = devices.enumerated().map { index, device in
            PrioritizedDevice(id: device.id, name: device.name, priority: index)
        }
        audioDeviceManager.updatePriorities(devices: updatedDevices)
    }
}

struct ActiveDeviceBadge: View {
    var body: some View {
        StatusBadge(text: "Active", systemImage: "waveform", style: .positive)
    }
}

struct InputModeCard: View {
    let mode: AudioInputMode
    let isSelected: Bool
    let action: () -> Void

    private var icon: String {
        switch mode {
        case .systemDefault: return "desktopcomputer"
        case .custom: return "mic"
        case .prioritized: return "list.number"
        }
    }

    private var description: String {
        switch mode {
        case .systemDefault: return "Use your Mac's default input"
        case .custom: return "Select a specific input device"
        case .prioritized: return "Set up device priority order"
        }
    }
    
    var body: some View {
        Button(action: action) {
            VStack(alignment: .leading, spacing: Spacing.m) {
                HStack(alignment: .top) {
                    IconTile(systemName: icon, size: 36, isProminent: isSelected)

                    Spacer(minLength: 0)

                    Image(systemName: isSelected ? "checkmark.circle.fill" : "circle")
                        .font(.system(size: 17))
                        .foregroundStyle(isSelected ? MonochromeStyle.primaryText : MonochromeStyle.tertiaryText)
                }
                
                VStack(alignment: .leading, spacing: 3) {
                    Text(mode.rawValue)
                        .font(.rowTitleEmphasized)
                        .foregroundStyle(MonochromeStyle.primaryText)
                    
                    Text(description)
                        .font(.rowDetail)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            .padding(Spacing.l)
            .surfaceCard(isSelected: isSelected, cornerRadius: 16)
            .contentShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(isSelected ? .isSelected : [])
    }
}

struct DeviceSelectionCard: View {
    let name: String
    let isSelected: Bool
    let isActive: Bool
    let action: () -> Void
    
    var body: some View {
        Button(action: action) {
            HStack(spacing: 14) {
                Image(systemName: isSelected ? "checkmark.circle.fill" : "circle")
                    .font(.system(size: 19))
                    .foregroundStyle(isSelected ? MonochromeStyle.primaryText : MonochromeStyle.tertiaryText)
                    .frame(width: IconTile.defaultSize)
                
                Text(name)
                    .font(isSelected ? .rowTitleEmphasized : .rowTitle)
                    .foregroundStyle(.primary)
                
                Spacer()
                
                if isActive {
                    ActiveDeviceBadge()
                }
            }
            .frame(minHeight: Spacing.rowMinHeight)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(isSelected ? .isSelected : [])
    }
}

struct DevicePriorityCard: View {
    let name: String
    let priority: Int?
    let isActive: Bool
    let isPrioritized: Bool
    let isAvailable: Bool
    let canMoveUp: Bool
    let canMoveDown: Bool
    let onTogglePriority: () -> Void
    let onMoveUp: () -> Void
    let onMoveDown: () -> Void
    
    var body: some View {
        HStack(spacing: 14) {
            // Priority number or dash
            Text(priority.map { "\($0 + 1)" } ?? "–")
                .font(.system(size: 14, weight: .semibold).monospacedDigit())
                .foregroundStyle(priority == nil ? MonochromeStyle.tertiaryText : MonochromeStyle.primaryText)
                .frame(width: IconTile.defaultSize, height: IconTile.defaultSize)
                .background(
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .fill(priority == nil ? Color.clear : MonochromeStyle.tileFill)
                )
            
            // Device name
            Text(name)
                .font(.rowTitle)
                .foregroundStyle(isAvailable ? .primary : .secondary)
            
            Spacer()
            
            // Status and Controls
            HStack(spacing: Spacing.s) {
                // Active status
                if isActive {
                    ActiveDeviceBadge()
                } else if !isAvailable && isPrioritized {
                    StatusBadge(text: "Unavailable", systemImage: "exclamationmark.triangle")
                }
                
                // Priority controls (only show if prioritized)
                if isPrioritized {
                    HStack(spacing: 0) {
                        Button(action: onMoveUp) {
                            Image(systemName: "chevron.up")
                        }
                        .disabled(!canMoveUp)
                        .help("Move up")
                        
                        Button(action: onMoveDown) {
                            Image(systemName: "chevron.down")
                        }
                        .disabled(!canMoveDown)
                        .help("Move down")
                    }
                    .buttonStyle(MonochromeIconButtonStyle())
                }
                
                // Toggle priority button
                Button(action: onTogglePriority) {
                    Image(systemName: isPrioritized ? "minus" : "plus")
                }
                .buttonStyle(MonochromeIconButtonStyle())
                .help(isPrioritized ? "Remove from priority list" : "Add to priority list")
            }
        }
        .frame(minHeight: Spacing.rowMinHeight)
    }
}
