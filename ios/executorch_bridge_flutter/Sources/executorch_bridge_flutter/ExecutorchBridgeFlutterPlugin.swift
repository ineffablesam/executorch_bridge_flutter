//
//  ExecutorchBridgeFlutterPlugin.swift
//  Runner (Flutter Bridge) - With Context Management
//
import Flutter
import UIKit
import ExecuTorchLLM

@objc public class ExecutorchBridgeFlutterPlugin: NSObject, FlutterPlugin, ExecutorchApi {
    // MARK: - Runner Holder
    private class RunnerHolder {
        var textRunner: TextRunner?
        var multimodalRunner: MultimodalRunner?

        func reset() {
            textRunner?.reset()
            multimodalRunner?.reset()
        }

        func clear() {
            textRunner = nil
            multimodalRunner = nil
        }
    }

    private let runnerHolder = RunnerHolder()
    private let runnerQueue = DispatchQueue(label: "com.executorch.runner", qos: .userInitiated)
    private var mainQueue = DispatchQueue.main
    private var flutterApi: ExecutorchFlutterApi?
    private var shouldStopGenerating = false
    private var isGenerating = false

    // Store model config
    private var currentModelPath: String?
    private var currentTokenizerPath: String?
    private var currentModelType: ModelType?
    private var lastPreloadedKey: String?

    // CONTEXT MANAGEMENT - NEW
    private var conversationHistory: [Message] = []
    private var systemPrompt: String?

    struct Message {
        let role: String  // "user" or "assistant"
        let content: String
    }

    @objc public static func register(with registrar: FlutterPluginRegistrar) {
        let messenger = registrar.messenger()
        let plugin = ExecutorchBridgeFlutterPlugin()

        ExecutorchApiSetup.setUp(binaryMessenger: messenger, api: plugin)
        plugin.flutterApi = ExecutorchFlutterApi(binaryMessenger: messenger)
    }

    // MARK: - Model Type Detection

    private enum ModelType {
        case gemma3
        case llama
        case llava
        case qwen3
        case phi4
        case smollm3
        case voxtral

        static func fromPath(_ path: String) -> ModelType {
            let filename = (path as NSString).lastPathComponent.lowercased()
            if filename.hasPrefix("gemma3") {
                return .gemma3
            } else if filename.hasPrefix("llama") {
                return .llama
            } else if filename.hasPrefix("llava") {
                return .llava
            } else if filename.hasPrefix("qwen3") {
                return .qwen3
            } else if filename.hasPrefix("phi4") {
                return .phi4
            } else if filename.contains("smollm3") {
                return .smollm3
            } else if filename.hasPrefix("voxtral") {
                return .voxtral
            }
            print("Unknown model type in path: \(path).")
            return .llama
        }
    }

    // MARK: - ExecutorchApi Implementation

    func loadModel(config: ModelConfig, completion: @escaping (Result<ModelResponse, Error>) -> Void) {
        runnerQueue.async { [weak self] in
            guard let self = self else {
                completion(.failure(NSError(domain: "ExecutorchBridge", code: -1,
                                            userInfo: [NSLocalizedDescriptionKey: "Plugin deallocated"])))
                return
            }

            do {
                guard let modelPath = config.modelPath,
                      let tokenizerPath = config.tokenizerPath else {
                    throw NSError(domain: "ExecutorchBridge", code: -2,
                               userInfo: [NSLocalizedDescriptionKey: "Model or tokenizer path is nil"])
                }

                print("=== Setting up Model ===")

                // Verify files exist
                let fileManager = FileManager.default
                guard fileManager.fileExists(atPath: modelPath) else {
                    throw NSError(domain: "ExecutorchBridge", code: -3,
                               userInfo: [NSLocalizedDescriptionKey: "Model file not found"])
                }

                guard fileManager.fileExists(atPath: tokenizerPath) else {
                    throw NSError(domain: "ExecutorchBridge", code: -4,
                               userInfo: [NSLocalizedDescriptionKey: "Tokenizer file not found"])
                }

                // Store paths
                self.currentModelPath = modelPath
                self.currentTokenizerPath = tokenizerPath
                let modelType = ModelType.fromPath(modelPath)
                self.currentModelType = modelType

                // Check if we need to reload
                let needsReload = self.lastPreloadedKey != (modelPath + "|" + tokenizerPath)
                self.lastPreloadedKey = modelPath + "|" + tokenizerPath

                print("Detected model type: \(modelType)")
                print("Needs reload: \(needsReload)")

                // Only clear if paths changed
                if needsReload {
                    print("🔄 Paths changed, clearing runners and context")
                    self.runnerHolder.clear()
                    self.conversationHistory.removeAll()  // Clear context on model change
                    self.systemPrompt = nil
                } else {
                    print("♻️ Reusing existing runner")
                }

                // Create appropriate runner
                switch modelType {
                case .llama:
                    if self.runnerHolder.textRunner == nil {
                        print("Creating TextRunner for Llama")
                        let specialTokens = [
                            "<|begin_of_text|>",
                            "<|end_of_text|>",
                            "<|reserved_special_token_0|>",
                            "<|reserved_special_token_1|>",
                            "<|finetune_right_pad_id|>",
                            "<|step_id|>",
                            "<|start_header_id|>",
                            "<|end_header_id|>",
                            "<|eom_id|>",
                            "<|eot_id|>",
                            "<|python_tag|>"
                        ] + (2..<256).map { "<|reserved_special_token_\($0)|>" }

                        self.runnerHolder.textRunner = TextRunner(
                            modelPath: modelPath,
                            tokenizerPath: tokenizerPath,
                            specialTokens: specialTokens
                        )
                    }

                case .qwen3, .phi4, .smollm3:
                    if self.runnerHolder.textRunner == nil {
                        self.runnerHolder.textRunner = TextRunner(
                            modelPath: modelPath,
                            tokenizerPath: tokenizerPath
                        )
                    }

                case .llava, .gemma3, .voxtral:
                    if self.runnerHolder.multimodalRunner == nil {
                        self.runnerHolder.multimodalRunner = MultimodalRunner(
                            modelPath: modelPath,
                            tokenizerPath: tokenizerPath
                        )
                    }
                }

                let response = ModelResponse(
                    success: true,
                    error: nil,
                    message: "Model setup completed - will load on first generation",
                    loadTime: nil
                )

                completion(.success(response))

            } catch let error as NSError {
                print("=== Model Setup Failed ===")
                print("Error: \(error.localizedDescription)")

                let response = ModelResponse(
                    success: false,
                    error: error.localizedDescription,
                    message: "Failed to setup model",
                    loadTime: nil
                )
                completion(.success(response))
            }
        }
    }

    // MARK: - Model Loading

    private func loadModelIfNeededSync(reportToUI: Bool) -> Bool {
        guard let modelPath = currentModelPath,
              let tokenizerPath = currentTokenizerPath,
              let modelType = currentModelType else {
            print("❌ Model not configured")
            return false
        }

        print("=== loadModelIfNeededSync ===")
        print("Model type: \(modelType)")

        // Create runner if needed
        switch modelType {
        case .llama:
            if runnerHolder.textRunner == nil {
                let specialTokens = [
                    "<|begin_of_text|>",
                    "<|end_of_text|>",
                    "<|reserved_special_token_0|>",
                    "<|reserved_special_token_1|>",
                    "<|finetune_right_pad_id|>",
                    "<|step_id|>",
                    "<|start_header_id|>",
                    "<|end_header_id|>",
                    "<|eom_id|>",
                    "<|eot_id|>",
                    "<|python_tag|>"
                ] + (2..<256).map { "<|reserved_special_token_\($0)|>" }

                runnerHolder.textRunner = TextRunner(
                    modelPath: modelPath,
                    tokenizerPath: tokenizerPath,
                    specialTokens: specialTokens
                )
            }
        case .qwen3, .phi4, .smollm3:
            if runnerHolder.textRunner == nil {
                runnerHolder.textRunner = TextRunner(
                    modelPath: modelPath,
                    tokenizerPath: tokenizerPath
                )
            }
        case .llava, .gemma3, .voxtral:
            if runnerHolder.multimodalRunner == nil {
                runnerHolder.multimodalRunner = MultimodalRunner(
                    modelPath: modelPath,
                    tokenizerPath: tokenizerPath
                )
            }
        }

        // Try to load
        if (modelType == .llama || modelType == .qwen3 || modelType == .phi4 || modelType == .smollm3),
           let runner = runnerHolder.textRunner {

            if runner.isLoaded() {
                print("✅ TextRunner already loaded")
                return true
            }

            print("⏳ Loading TextRunner...")
            let start = Date()

            do {
                try runner.load()
                let dur = Date().timeIntervalSince(start)
                print("✅ TextRunner loaded in \(String(format: "%.2f", dur))s")
                return true

            } catch let error as NSError {
                let dur = Date().timeIntervalSince(start)

                if error.code == 32 {
                    print("⚠️ Tokenizer error code 32 - IGNORING and treating as loaded")
                    return true
                }

                print("❌ Non-tokenizer error, cannot continue")
                return false
            }

        } else if let runner = runnerHolder.multimodalRunner {

            if runner.isLoaded() {
                print("✅ MultimodalRunner already loaded")
                return true
            }

            print("⏳ Loading MultimodalRunner...")
            let start = Date()

            do {
                try runner.load()
                let dur = Date().timeIntervalSince(start)
                print("✅ MultimodalRunner loaded in \(String(format: "%.2f", dur))s")
                return true

            } catch let error as NSError {
                if error.code == 32 {
                    print("⚠️ Tokenizer error code 32 - IGNORING and treating as loaded")
                    return true
                }

                return false
            }
        }

        print("❌ No runner available")
        return false
    }

    func isModelLoaded() throws -> Bool {
        let textLoaded = runnerHolder.textRunner?.isLoaded() ?? false
        let multimodalLoaded = runnerHolder.multimodalRunner?.isLoaded() ?? false
        return textLoaded || multimodalLoaded
    }

    func unloadModel() throws {
        runnerQueue.async { [weak self] in
            guard let self = self else { return }
            print("Unloading model...")
            self.runnerHolder.clear()
            self.currentModelPath = nil
            self.currentTokenizerPath = nil
            self.currentModelType = nil
            self.lastPreloadedKey = nil
            self.conversationHistory.removeAll()  // Clear context
            self.systemPrompt = nil
        }
    }

    // MARK: - Context Management (NEW)

    /// Clear conversation history (add this to your Pigeon API)
    func clearContext() throws {
        conversationHistory.removeAll()
        systemPrompt = nil
        print("🗑️ Context cleared. History count: 0")
    }

    /// Set system prompt (add this to your Pigeon API)
    func setSystemPrompt(prompt: String) throws {
        systemPrompt = prompt
        print("📝 System prompt set: \(prompt.prefix(50))...")
    }

    /// Build full prompt with conversation history
    private func buildPromptWithHistory(userMessage: String) -> String {
        guard let modelType = currentModelType else {
            return userMessage
        }

        // Add new user message to history
        conversationHistory.append(Message(role: "user", content: userMessage))

        print("💬 Building prompt with \(conversationHistory.count) messages")

        // Build formatted prompt based on model type
        switch modelType {
        case .llama:
            return buildLlamaPrompt()
        case .qwen3, .smollm3:
            return buildChatMLPrompt()
        case .phi4:
            return buildPhi4Prompt()
        case .gemma3:
            return buildGemma3Prompt()
        case .llava:
            return buildLlavaPrompt()
        case .voxtral:
            return buildVoxtralPrompt()
        }
    }

    private func buildLlamaPrompt() -> String {
        var prompt = "<|begin_of_text|>"

        // Add system prompt if exists
        if let sys = systemPrompt {
            prompt += "<|start_header_id|>system<|end_header_id|>\n\n\(sys)<|eot_id|>"
        }

        // Add conversation history
        for msg in conversationHistory {
            if msg.role == "user" {
                prompt += "<|start_header_id|>user<|end_header_id|>\n\n\(msg.content)<|eot_id|>"
            } else {
                prompt += "<|start_header_id|>assistant<|end_header_id|>\n\n\(msg.content)<|eot_id|>"
            }
        }

        // Add assistant prefix for response
        prompt += "<|start_header_id|>assistant<|end_header_id|>\n\n"

        return prompt
    }

    private func buildChatMLPrompt() -> String {
        var prompt = ""

        // Add system prompt if exists
        if let sys = systemPrompt {
            prompt += "<|im_start|>system\n\(sys)<|im_end|>\n"
        }

        // Add conversation history
        for msg in conversationHistory {
            prompt += "<|im_start|>\(msg.role)\n\(msg.content)<|im_end|>\n"
        }

        // Add assistant prefix
        prompt += "<|im_start|>assistant\n"

        return prompt
    }

    private func buildPhi4Prompt() -> String {
        var prompt = ""

        // Add system prompt if exists
        if let sys = systemPrompt {
            prompt += "<|system|>\n\(sys)<|end|>\n"
        }

        // Add conversation history
        for msg in conversationHistory {
            if msg.role == "user" {
                prompt += "<|user|>\n\(msg.content)<|end|>\n"
            } else {
                prompt += "<|assistant|>\n\(msg.content)<|end|>\n"
            }
        }

        // Add assistant prefix
        prompt += "<|assistant|>\n"

        return prompt
    }

    private func buildGemma3Prompt() -> String {
        var prompt = "<bos>"

        // Add conversation history
        for msg in conversationHistory {
            if msg.role == "user" {
                prompt += "<start_of_turn>user\n\(msg.content)<end_of_turn>\n"
            } else {
                prompt += "<start_of_turn>model\n\(msg.content)<end_of_turn>\n"
            }
        }

        // Add assistant prefix
        prompt += "<start_of_turn>model\n"

        return prompt
    }

    private func buildLlavaPrompt() -> String {
        // Llava typically uses simpler format
        var prompt = ""

        if let sys = systemPrompt {
            prompt += "\(sys)\n\n"
        }

        for msg in conversationHistory {
            if msg.role == "user" {
                prompt += "USER: \(msg.content)\n"
            } else {
                prompt += "ASSISTANT: \(msg.content)\n"
            }
        }

        prompt += "ASSISTANT: "

        return prompt
    }

    private func buildVoxtralPrompt() -> String {
        // Similar to Llama format
        return buildLlamaPrompt()
    }

    // MARK: - Text generation (MODIFIED)

    func generateText(prompt: String, config: GenerationConfig, completion: @escaping (Result<ModelResponse, Error>) -> Void) {
        runnerQueue.async { [weak self] in
            guard let self = self else { return }

            self.isGenerating = true
            self.shouldStopGenerating = false

            print("=== Starting Generation ===")

            guard let modelType = self.currentModelType else {
                self.mainQueue.async {
                    self.flutterApi?.onError(error: "Model type unknown") { _ in }
                }
                completion(.success(ModelResponse(success: false, error: "Model type unknown", message: nil, loadTime: nil)))
                self.isGenerating = false
                return
            }

            // Load model if needed
            let loadSuccess = self.loadModelIfNeededSync(reportToUI: true)
            if !loadSuccess {
                print("❌ Load returned false, but attempting generation anyway...")
            }

            let sequenceLength = (modelType == .llava || modelType == .gemma3 || modelType == .voxtral) ? 768 : ((modelType == .llama || modelType == .phi4) ? 128 : 768)

            let generationConfig = Config()
            generationConfig.sequenceLength = Int(config.sequenceLength ?? Int64(sequenceLength))
            if let maxTokens = config.maximumNewTokens {
                generationConfig.maximumNewTokens = Int(maxTokens)
            }

            // Build prompt with conversation history
            let formatted = self.buildPromptWithHistory(userMessage: prompt)

            print("📋 Full prompt with history:")
            print(formatted.prefix(500))  // Print first 500 chars for debugging

            var tokens: [String] = []
            var tokenCount = 0
            var fullText = ""
            var lastSpeedMeasurement = Date()

            do {
                guard let runner = self.runnerHolder.textRunner else {
                    throw NSError(domain: "ExecutorchBridge", code: -1,
                                userInfo: [NSLocalizedDescriptionKey: "No runner available"])
                }

                print("📡 Calling runner.generate()...")

                try runner.generate(formatted, generationConfig) { [weak self] token in
                    guard let self = self else { return }

                    if self.shouldStopGenerating {
                        runner.stop()
                        return
                    }

                    // Filter out prompt echo and stop tokens
                    if token != formatted && !self.isStopToken(token, for: modelType) {
                        tokens.append(token)
                        tokenCount += 1
                        fullText += token

                        // Batch tokens
                        if tokens.count > 2 {
                            let batchText = tokens.joined()
                            tokens.removeAll()

                            let now = Date()
                            let elapsed = now.timeIntervalSince(lastSpeedMeasurement)
                            let speed = elapsed > 0 ? Double(2) / elapsed : 0.0
                            lastSpeedMeasurement = now

                            let tokenData = TokenData(
                                token: batchText,
                                tokenCount: Int64(tokenCount),
                                tokensPerSecond: speed
                            )

                            self.mainQueue.async {
                                self.flutterApi?.onTokenGenerated(token: tokenData) { _ in }
                            }
                        }
                    } else if self.isStopToken(token, for: modelType) {
                        print("🛑 Stop token: '\(token)'")
                        self.shouldStopGenerating = true
                        runner.stop()
                    }
                }

                // Send remaining tokens
                if !tokens.isEmpty {
                    let batchText = tokens.joined()
                    let tokenData = TokenData(
                        token: batchText,
                        tokenCount: Int64(tokenCount),
                        tokensPerSecond: 0.0
                    )
                    self.mainQueue.async {
                        self.flutterApi?.onTokenGenerated(token: tokenData) { _ in }
                    }
                }

                print("✅ Generation completed. Total tokens: \(tokenCount)")

                // Add assistant response to history
                self.conversationHistory.append(Message(role: "assistant", content: fullText))
                print("💾 Context saved. Total messages: \(self.conversationHistory.count)")

                self.mainQueue.async {
                    self.flutterApi?.onGenerationComplete(fullText: fullText, totalTokens: Int64(tokenCount)) { _ in }
                }

                completion(.success(ModelResponse(success: true, error: nil, message: "Generation completed", loadTime: nil)))

            } catch let error as NSError {
                print("💥 Generation error:")
                print("   Code: \(error.code)")
                print("   Description: \(error.localizedDescription)")

                self.mainQueue.async {
                    self.flutterApi?.onError(error: error.localizedDescription) { _ in }
                }

                completion(.success(ModelResponse(success: false, error: error.localizedDescription, message: nil, loadTime: nil)))
            }

            self.isGenerating = false
            // DON'T RESET - this preserves context!
            // self.runnerHolder.textRunner?.reset()  // ❌ REMOVED
        }
    }

    func stopGeneration() throws {
        shouldStopGenerating = true
        print("Stop generation requested")
    }

    func getMemoryInfo() throws -> MemoryInfo {
        let usedMB = usedMemoryInMB()
        let availableMB = availableMemoryInMB()

        return MemoryInfo(
            usedMemoryMB: Int64(usedMB),
            availableMemoryMB: Int64(availableMB)
        )
    }

    func validateFilePath(path: String) throws -> Bool {
        let exists = FileManager.default.fileExists(atPath: path)
        return exists
    }

    // MARK: - Memory Utilities

    private func usedMemoryInMB() -> Int {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info>.size) / 4

        let kerr: kern_return_t = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }

        guard kerr == KERN_SUCCESS else { return 0 }
        return Int(info.phys_footprint / 0x100000)
    }

    private func availableMemoryInMB() -> Int {
        return Int(os_proc_available_memory() / 0x100000)
    }

    // MARK: - Helper methods

    private func isStopToken(_ token: String, for modelType: ModelType) -> Bool {
        switch modelType {
        case .gemma3:
            return token == "<end_of_turn>"
        case .llama:
            return token == "<|eot_id|>" || token == "<|end_of_text|>"
        case .phi4:
            return token == "<|end|>"
        case .qwen3, .smollm3:
            return token == "<|im_end|>"
        case .llava:
            return token == "</s>"
        case .voxtral:
            return false
        }
    }
}