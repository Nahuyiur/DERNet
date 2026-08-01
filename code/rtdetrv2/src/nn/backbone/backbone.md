```mermaid
graph TD
    %% --- 样式定义 ---
    classDef tensor fill:#e3f2fd,stroke:#1565c0,stroke-width:1px,color:#0d47a1,rx:5,ry:5;
    classDef stem fill:#fce4ec,stroke:#c2185b,stroke-width:2px;
    classDef block_norm fill:#e0f2f1,stroke:#00695c,stroke-width:1px;
    classDef block_down fill:#ffe0b2,stroke:#ef6c00,stroke-width:2px;
    classDef output fill:#ccff90,stroke:#33691e,stroke-width:2px,stroke-dasharray: 5 5;
    classDef op_add fill:#f5f5f5,stroke:#333,stroke-width:1px;

    %% --- 主流程 ---
    subgraph Original_Model ["Original PResNet-18-vd"]
        direction TB
        
        Input(["Input Image<br/>(B, 3, 640, 640)"]):::tensor
        
        %% Stem Layer
        subgraph Stem ["Stem (Deep Stem)"]
            direction TB
            S_C1["Conv 3x3, s2 (32ch)"]:::stem
            S_C2["Conv 3x3, s1 (32ch)"]:::stem
            S_C3["Conv 3x3, s1 (64ch)"]:::stem
            S_MP["MaxPool 3x3, s2"]:::stem
            
            T_Stem(["Feat: (B, 64, 160, 160)"]):::tensor
            
            Input --> S_C1 --> S_C2 --> S_C3 --> S_MP --> T_Stem
        end

        %% Stage 2
        subgraph Stage2 ["Stage 2 (Output Stride 4)"]
            direction TB
            S2_B1["BasicBlock (s=1)<br/>64 -> 64"]:::block_norm
            S2_B2["BasicBlock (s=1)<br/>64 -> 64"]:::block_norm
            T_S2(["Feat: (B, 64, 160, 160)"]):::tensor
            
            T_Stem --> S2_B1 --> S2_B2 --> T_S2
        end

        %% Stage 3
        subgraph Stage3 ["Stage 3 (Output Stride 8)"]
            direction TB
            S3_B1["BasicBlock (s=2)<br/>Downsample<br/>64 -> 128"]:::block_down
            S3_B2["BasicBlock (s=1)<br/>128 -> 128"]:::block_norm
            T_S3(["Feat: (B, 128, 80, 80)"]):::tensor
            
            T_S2 --> S3_B1 --> S3_B2 --> T_S3
        end

        %% Stage 4
        subgraph Stage4 ["Stage 4 (Output Stride 16)"]
            direction TB
            S4_B1["BasicBlock (s=2)<br/>Downsample<br/>128 -> 256"]:::block_down
            S4_B2["BasicBlock (s=1)<br/>256 -> 256"]:::block_norm
            T_S4(["Feat: (B, 256, 40, 40)"]):::tensor
            
            T_S3 --> S4_B1 --> S4_B2 --> T_S4
        end

        %% Stage 5
        subgraph Stage5 ["Stage 5 (Output Stride 32)"]
            direction TB
            S5_B1["BasicBlock (s=2)<br/>Downsample<br/>256 -> 512"]:::block_down
            S5_B2["BasicBlock (s=1)<br/>512 -> 512"]:::block_norm
            T_S5(["Feat: (B, 512, 20, 20)"]):::tensor
            
            T_S4 --> S5_B1 --> S5_B2 --> T_S5
        end

        %% Outputs
        Out1("Out C3<br/>Stride 8"):::output
        Out2("Out C4<br/>Stride 16"):::output
        Out3("Out C5<br/>Stride 32"):::output

        T_S3 -.-> Out1
        T_S4 -.-> Out2
        T_S5 -.-> Out3
    end

    %% --- BasicBlock 细节 ---
    subgraph Detail_BB ["Detail: BasicBlock (Downsample vs Normal)"]
        direction TB
        DA_In(["Input X"]):::tensor
        
        %% 分支结构
        subgraph Branch_Main ["Main Branch"]
            direction TB
            M_C1["Conv 3x3, stride=s"]
            M_BN1["BN + ReLU"]
            M_C2["Conv 3x3, stride=1"]
            M_BN2["BN"]
            
            M_C1 --> M_BN1 --> M_C2 --> M_BN2
        end
        
        subgraph Branch_Short ["Shortcut"]
            direction TB
            S_Check{{"Stride=2 ?"}}
            
            subgraph Path_Down ["VD Downsample"]
                direction TB
                S_Pool["AvgPool 2x2"]:::block_down
                S_C1x1["Conv 1x1"]:::block_down
                S_Pool --> S_C1x1
            end
            
            subgraph Path_Norm ["Identity"]
                direction TB
                S_Id["Direct / Conv 1x1"]:::block_norm
            end
            
            S_Check -- Yes --> Path_Down
            S_Check -- No --> Path_Norm
        end
        
        DA_In --> Branch_Main
        DA_In --> Branch_Short
        
        %% 合并 (圆角矩形 Add)
        M_BN2 & Path_Down & Path_Norm --> DA_Add(Add):::op_add
        DA_Add --> DA_Act[ReLU] --> DA_Out(["Output X"]):::tensor
    end
```

```mermaid
graph TD
    %% --- 样式定义 ---
    classDef tensor fill:#e3f2fd,stroke:#1565c0,stroke-width:1px,color:#0d47a1,rx:5,ry:5;
    classDef wdc_block fill:#fff9c4,stroke:#fbc02d,stroke-width:2px;
    classDef basic_down fill:#ffe0b2,stroke:#ef6c00,stroke-width:2px;
    classDef output fill:#ccff90,stroke:#33691e,stroke-width:2px,stroke-dasharray: 5 5;
    classDef op_detail fill:#ffffff,stroke:#616161,stroke-width:1px;
    classDef op_add fill:#f5f5f5,stroke:#333,stroke-width:1px;

    %% --- 主流程 ---
    subgraph WDC_Model ["PResNet_WDC_NDS (Scale: ResNet-18)"]
        direction TB
        
        Input(["Input Image<br/>(B, 3, 640, 640)"]):::tensor
        
        %% Stem (Same)
        Stem["Stem (Deep Stem)<br/>Out: (B, 64, 160, 160)"]:::basic_down
        Input --> Stem

        %% Stage 2 (Mixed)
        subgraph Stage2 ["Stage 2 (All WDC)"]
            T_S1(["(B, 64, 160, 160)"]):::tensor
            S2_W1["WDC Block<br/>(Stride 1)"]:::wdc_block
            S2_W2["WDC Block<br/>(Stride 1)"]:::wdc_block
            T_S2(["(B, 64, 160, 160)"]):::tensor
            
            Stem --> T_S1 --> S2_W1 --> S2_W2 --> T_S2
        end

        %% Stage 3 (Mixed)
        subgraph Stage3 ["Stage 3 (Mixed)"]
            S3_B1["BasicBlock (Downsample)<br/>s=2, 64->128"]:::basic_down
            T_S3_M(["(B, 128, 80, 80)"]):::tensor
            S3_W2["WDC Block<br/>(Stride 1)"]:::wdc_block
            T_S3(["(B, 128, 80, 80)"]):::tensor
            
            T_S2 --> S3_B1 --> T_S3_M --> S3_W2 --> T_S3
        end

        %% Stage 4 (Mixed)
        subgraph Stage4 ["Stage 4 (Mixed)"]
            S4_B1["BasicBlock (Downsample)<br/>s=2, 128->256"]:::basic_down
            T_S4_M(["(B, 256, 40, 40)"]):::tensor
            S4_W2["WDC Block<br/>(Stride 1)"]:::wdc_block
            T_S4(["(B, 256, 40, 40)"]):::tensor
            
            T_S3 --> S4_B1 --> T_S4_M --> S4_W2 --> T_S4
        end

        %% Stage 5 (Mixed)
        subgraph Stage5 ["Stage 5 (Mixed)"]
            S5_B1["BasicBlock (Downsample)<br/>s=2, 256->512"]:::basic_down
            T_S5_M(["(B, 512, 20, 20)"]):::tensor
            S5_W2["WDC Block<br/>(Stride 1)"]:::wdc_block
            T_S5(["(B, 512, 20, 20)"]):::tensor
            
            T_S4 --> S5_B1 --> T_S5_M --> S5_W2 --> T_S5
        end
        
        T_S3 -.-> Out1("Out C3"):::output
        T_S4 -.-> Out2("Out C4"):::output
        T_S5 -.-> Out3("Out C5"):::output
    end

    %% --- WDC 细节 (垂直布局) ---
    subgraph WDC_Op_Detail ["Detail: WDC Operation (Stride=1)"]
        direction TB
        W_In(["Input X<br/>(B, C, H, W)"]):::tensor
        
        %% Step 1: Projection
        CV1["Conv 1x1<br/>Reduce Chan (C -> C/2)"]:::op_detail
        T_Hid(["Hidden<br/>(B, C/2, H, W)"]):::tensor
        
        %% Step 2: DWT
        DWT["Haar DWT<br/>(Split Frequency)"]:::op_detail
        
        subgraph Freq_Domain ["Frequency Domain (H/2, W/2)"]
            direction TB
            subgraph Low_Path ["Low Frequency"]
                direction TB
                LL(["LL"]):::tensor
                CDC["RepCDC<br/>Metric Learning"]:::op_detail
                LL --> CDC
            end
            
            subgraph High_Path ["High Frequency"]
                direction TB
                HF(["LH, HL, HH"]):::tensor
                Gate["Gate Net<br/>Sigmoid"]:::op_detail
                HF --> Gate
            end
            
            %% Code: ll_refined = feat_ll * (1 + gate)
            OnePlus["(1 + gate)"]:::op_detail
            MulLL["ElementWise<br/>Mul"]:::op_detail
            Gate --> OnePlus
            CDC & OnePlus --> MulLL
        end
        
        %% Step 3: IDWT & Out
        IDWT["Haar IDWT<br/>(Reconstruct)"]:::op_detail
        T_Rec(["Reconstructed<br/>(B, C/2, H, W)"]):::tensor
        CV2["Conv 1x1<br/>Expand (C/2 -> C)"]:::op_detail
        
        %% Connections
        W_In --> CV1 --> T_Hid --> DWT
        DWT --> Low_Path & High_Path
        %% IDWT consumes (LL_refined, LH, HL, HH)
        MulLL --> IDWT
        HF --> IDWT
        IDWT --> T_Rec --> CV2
        
        %% Residual (圆角矩形 Add)
        AddW(Add):::op_add
        W_In --> AddW
        CV2 --> AddW --> ActW[SiLU] --> W_Out(["Output X"]):::tensor
    end
```

```mermaid
graph TD
    %% --- 样式定义 ---
    classDef tensor fill:#e3f2fd,stroke:#1565c0,stroke-width:1px,color:#0d47a1,rx:5,ry:5;
    classDef wdc_block fill:#fff9c4,stroke:#fbc02d,stroke-width:2px;
    classDef basic_down fill:#ffe0b2,stroke:#ef6c00,stroke-width:2px;
    classDef output fill:#ccff90,stroke:#33691e,stroke-width:2px,stroke-dasharray: 5 5;
    classDef op_detail fill:#ffffff,stroke:#616161,stroke-width:1px;
    classDef op_add fill:#f5f5f5,stroke:#333,stroke-width:1px;

    %% --- 主流程 (整个Backbone) ---
    %% 说明：PResNet_WDC_NDS 只替换 stride=1 的 BasicBlock；具体替换哪些 stage 由 wdc_stages 控制。
    %% WDC Block 的内部堆叠由 wdc_n + wdc_stack_mode 决定。
    subgraph WDC_Backbone ["PResNet_WDC_NDS (Configurable WDC stacking)"]
        direction TB
        
        Input(["Input Image<br/>(B, 3, 640, 640)"]):::tensor
        Stem["Stem (Deep Stem)<br/>Out: (B, 64, 160, 160)"]:::basic_down
        Input --> Stem

        subgraph Stage2 ["Stage 2 (stride=4)"]
            T_S1(["(B, 64, 160, 160)"]):::tensor
            S2_W1["WDC Block (stride=1)<br/>wdc_n=N, mode∈{op,residual,shared}"]:::wdc_block
            S2_W2["WDC Block (stride=1)<br/>wdc_n=N, mode∈{op,residual,shared}"]:::wdc_block
            T_S2(["(B, 64, 160, 160)"]):::tensor
            Stem --> T_S1 --> S2_W1 --> S2_W2 --> T_S2
        end

        subgraph Stage3 ["Stage 3 (stride=8)"]
            S3_B1["BasicBlock (Downsample)<br/>s=2"]:::basic_down
            T_S3_M(["(B, 128, 80, 80)"]):::tensor
            S3_W2["WDC Block (stride=1)<br/>wdc_n=N, mode∈{op,residual,shared}"]:::wdc_block
            T_S3(["(B, 128, 80, 80)"]):::tensor
            T_S2 --> S3_B1 --> T_S3_M --> S3_W2 --> T_S3
        end

        subgraph Stage4 ["Stage 4 (stride=16)"]
            S4_B1["BasicBlock (Downsample)<br/>s=2"]:::basic_down
            T_S4_M(["(B, 256, 40, 40)"]):::tensor
            S4_W2["WDC Block (stride=1)<br/>wdc_n=N, mode∈{op,residual,shared}"]:::wdc_block
            T_S4(["(B, 256, 40, 40)"]):::tensor
            T_S3 --> S4_B1 --> T_S4_M --> S4_W2 --> T_S4
        end

        subgraph Stage5 ["Stage 5 (stride=32)"]
            S5_B1["BasicBlock (Downsample)<br/>s=2"]:::basic_down
            T_S5_M(["(B, 512, 20, 20)"]):::tensor
            S5_W2["WDC Block (stride=1)<br/>wdc_n=N, mode∈{op,residual,shared}"]:::wdc_block
            T_S5(["(B, 512, 20, 20)"]):::tensor
            T_S4 --> S5_B1 --> T_S5_M --> S5_W2 --> T_S5
        end

        T_S3 -.-> Out1("Out C3"):::output
        T_S4 -.-> Out2("Out C4"):::output
        T_S5 -.-> Out3("Out C5"):::output
    end

    %% --- 内部细节：三种堆叠语义（对应 presnet.py 实现） ---
    subgraph WDC_Stacking ["Detail: WDC Block stacking semantics (stride=1)"]
        direction TB

        %% Mode A: op (whole op stacking)
        subgraph ModeOp ["stack_mode='op' (whole _WDCOp, xN)"]
            direction TB
            OP_In(["Input X"]):::tensor
            OP_One["_WDCOp<br/>(cv1 + freq + cv2 + add + act)"]:::wdc_block
            OP_Out(["Output"]):::tensor
            OP_In --> OP_One --> OP_Out
            OP_One -.->|"repeat xN sequentially"| OP_One
        end

        %% Mode B: residual (cv1/cv2 are inside each residual unit)
        subgraph ModeResidual ["stack_mode='residual' (_WDCResidualUnit xN, single add+act)"]
            direction TB
            RS_In(["Input X"]):::tensor
            RS_Add(Add):::op_add
            RS_Act["Act (SiLU)"]:::op_detail
            RS_Out(["Output"]):::tensor

            subgraph RS_Units ["Units (xN)\n(each unit has its own cv1/cv2)"]
                direction TB
                style RS_Units fill:#fff3e0,stroke:#ff9800,stroke-width:2px,stroke-dasharray: 5 5
                RS_CV1["cv1: Conv 1x1 (C -> C_hidden)"]:::op_detail
                RS_Freq["freq: DWT -> (CDC + gate) -> IDWT"]:::op_detail
                RS_CV2["cv2: Conv 1x1 (C_hidden -> C)"]:::op_detail
                RS_CV1 --> RS_Freq --> RS_CV2
                RS_CV2 -.->|"to next unit"| RS_CV1
            end

            RS_In --> RS_CV1
            RS_In --> RS_Add
            RS_CV2 --> RS_Add --> RS_Act --> RS_Out
        end

        %% Mode C: shared (cv1/cv2 happen only once)
        subgraph ModeShared ["stack_mode='shared' (shared cv1/cv2, freq-unit xN, single add+act)"]
            direction TB
            SH_In(["Input X"]):::tensor
            SH_Add(Add):::op_add
            SH_Act["Act (SiLU)"]:::op_detail
            SH_Out(["Output"]):::tensor

            SH_CV1["cv1 (once): Conv 1x1 (C -> C_hidden)"]:::op_detail
            SH_CV2["cv2 (once): Conv 1x1 (C_hidden -> C)"]:::op_detail

            subgraph SH_FreqUnits ["Freq Units (xN)\n(DWT -> CDC+gate -> IDWT) in hidden space"]
                direction TB
                style SH_FreqUnits fill:#e8f5e9,stroke:#43a047,stroke-width:2px,stroke-dasharray: 5 5
                SH_DWT["Haar DWT"]:::op_detail
                SH_CDC["LL -> RepCDC"]:::op_detail
                SH_Gate["HF -> Gate (Sigmoid)"]:::op_detail
                SH_Mul["LL_refined = CDC * (1 + gate)"]:::op_detail
                SH_IDWT["Haar IDWT (uses LH/HL/HH)"]:::op_detail
                SH_DWT --> SH_CDC
                SH_DWT --> SH_Gate
                SH_CDC & SH_Gate --> SH_Mul --> SH_IDWT
                SH_IDWT -.->|"repeat xN sequentially"| SH_DWT
            end

            SH_In --> SH_CV1 --> SH_DWT
            SH_In --> SH_Add
            SH_IDWT --> SH_CV2 --> SH_Add --> SH_Act --> SH_Out
        end
    end
```

