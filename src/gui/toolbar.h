// see https://github.com/ocornut/imgui/issues/2648
void CuRast::makeToolbar(){

	auto editor = CuRast::instance;
	auto& scene = editor->scene;
	auto drawlist = ImGui::GetForegroundDrawList();

	ImVec2 toolbar_start = ImVec2(0, 19);

	ImGui::SetNextWindowPos(toolbar_start);
	ImVec2 requested_size = ImVec2(VKRenderer::width, 0.0f);
	ImGui::SetNextWindowSize(requested_size);

	struct Section{
		float x_start;
		float x_end;
		float y_start;
		float y_end;
		string label;
		ImVec2 CurrLineSize;
		ImVec2 PrevLineSize;
	};

	vector<Section> sections;

	auto startSection = [&](string label){
		// ImGui::SameLine();

		ImGuiWindow* window = ImGui::GetCurrentWindow();

		Section section;
		section.x_start = ImGui::GetCursorPosX();
		section.y_start = ImGui::GetCursorPosY();
		section.CurrLineSize = window->DC.CurrLineSize;
		section.PrevLineSize = window->DC.PrevLineSize;
		section.label = label;

		sections.push_back(section);

		ImGui::BeginGroup();
	};

	auto endSection = [&](){
		ImGui::EndGroup();

		ImGui::SameLine();
		float x = ImGui::GetCursorPosX();
		ImU32 color = IM_COL32(255, 255, 255, 75);
		drawlist->AddLine({x - 4.0f, 51.0f - 32.0f}, {x - 4.0f, 120.0f - 32.0f}, color, 1.0f);

		Section& section = sections[sections.size() - 1];
		section.x_end = x;

		ImGuiWindow* window = ImGui::GetCurrentWindow();
		window->DC.CurrLineSize = section.CurrLineSize;
		window->DC.PrevLineSize = section.PrevLineSize;
	};

	auto startHighlightButtonIf = [&](bool condition){
		ImGuiStyle* style = &ImGui::GetStyle();
		ImVec4* colors = style->Colors;
		ImVec4 color = colors[ImGuiCol_Button];

		if(condition){
			color = ImVec4(0.06f, 0.53f, 0.98f, 1.00f);
		}
		ImGui::PushStyleColor(ImGuiCol_Button, color);
	};

	auto endHighlightButtonIf = [&](){
		ImGui::PopStyleColor(1);
	};
	
	uint32_t flags = ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoScrollbar;
	ImGui::Begin("Toolbar", nullptr, flags);

	
	ImGui::PushStyleColor(ImGuiCol_Button, ImVec4{0.0f, 0.0f, 0.0f, 0.0f});
	{
		ImVec2 buttonSize = ImVec2(32.0f, 32.0f);
		float symbolSize = 32.0f;
		ImVec4 bg_col = ImVec4(0.0f, 0.0f, 0.0f, 0.0f);
		ImVec4 tint_col = ImVec4(1.0f, 1.0f, 1.0f, 1.0f);
		float iconSize = 16.0f;

		if (ImGui::BeginTable("ToolbarTable", 3, ImGuiTableFlags_SizingFixedFit)){

			{ // WIDGETS

				ImGui::TableNextRow();
				ImGui::TableSetColumnIndex(0);
				// ImGui::AlignTextToFramePadding();
				startSection("Widgets");

				// ImGui::SameLine();
				startHighlightButtonIf(CuRastSettings::showKernelInfos);
				if(ImGui::Button("Kernels")){
					CuRastSettings::showKernelInfos = !CuRastSettings::showKernelInfos;
				}
				endHighlightButtonIf();

				ImGui::SameLine();
				startHighlightButtonIf(CuRastSettings::showMemoryInfos);
				if(ImGui::Button("Memory")){
					CuRastSettings::showMemoryInfos = !CuRastSettings::showMemoryInfos;
				}
				endHighlightButtonIf();

				// ImGui::SameLine();
				startHighlightButtonIf(CuRastSettings::showTimingInfos);
				if(ImGui::Button("Timings")){
					CuRastSettings::showTimingInfos = !CuRastSettings::showTimingInfos;
				}
				endHighlightButtonIf();

				ImGui::SameLine();
				startHighlightButtonIf(CuRastSettings::showStats);
				if(ImGui::Button("Stats")){
					CuRastSettings::showStats = !CuRastSettings::showStats;
				}
				endHighlightButtonIf();

				startHighlightButtonIf(CuRastSettings::showOverlay);
				if(ImGui::Button("Overlay")){
					CuRastSettings::showOverlay = !CuRastSettings::showOverlay;
				}
				endHighlightButtonIf();

				endSection();
			}
			

			{ // DEV
				ImGui::TableSetColumnIndex(1);

				startSection("Dev");
				
				endSection();

			}

			{ // Appearance
				ImGui::TableSetColumnIndex(2);

				startSection("Appearance");

				ImGui::Text("Background:");
				ImGui::SameLine();
				static int bg = 1;
				ImGui::RadioButton("blueish##background", &bg, 1);
				ImGui::SameLine();
				ImGui::RadioButton("white##background", &bg, 2);
				ImGui::SameLine();
				ImGui::RadioButton("black##background", &bg, 3);
				if(bg == 1) CuRastSettings::background = {0.3f, 0.4f, 0.5f, 1.0f};
				if(bg == 2) CuRastSettings::background = {1.0f, 1.0f, 1.0f, 1.0f};
				if(bg == 3) CuRastSettings::background = {0.0f, 0.0f, 0.0f, 1.0f};
				
				endSection();
			}

			ImGui::EndTable();
		}

		// ImGui::Text(" ");

	}

	ImGui::PopStyleColor(1);

	ImVec2 wpos = ImGui::GetWindowPos();
	ImVec2 toolbar_end = ImVec2{wpos.x + ImGui::GetWindowWidth(), wpos.y + ImGui::GetWindowHeight()};
	// ImGui::GetForegroundDrawList()->AddRect( start, end, IM_COL32( 255, 255, 0, 255 ) );


	ImGui::End();

	{ // TOOLBAR SECTION LABELS
		uint32_t flags = ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoScrollbar;
		ImGui::Begin("Toolbar", nullptr, flags);

		ImGui::PushStyleColor(ImGuiCol_Text, ImVec4{1.0f, 1.0f, 1.0f, 0.5f});

		for(Section section : sections){

			float x_center = (section.x_end + section.x_start) / 2.0f;
			float width = ImGui::CalcTextSize(section.label.c_str()).x;
			float x = x_center - width / 2.0f;

			ImGui::SetCursorPosX(x);
			ImGui::Text(section.label.c_str());
			ImGui::SameLine();

		}

		ImGui::Text(" ");

		ImGui::PopStyleColor(1);

		ImGui::End();
	}

}