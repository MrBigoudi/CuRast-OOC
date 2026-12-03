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

		if (ImGui::BeginTable("ToolbarTable", 4, ImGuiTableFlags_SizingFixedFit)){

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

				ImGui::SameLine();
				startHighlightButtonIf(CuRastSettings::showBenchmarking);
				if(ImGui::Button("Benchmarking")){
					CuRastSettings::showBenchmarking = !CuRastSettings::showBenchmarking;
				}
				endHighlightButtonIf();

				endSection();
			}
			

			{ // DEV
				ImGui::TableSetColumnIndex(1);

				startSection("Dev");

				ImGui::Checkbox("Bounding boxes", &CuRastSettings::showBoundingBoxes);
				#if CURAST_WITH_NEURAL
				if(OocSimLodSettings::IS_USING_NN){
					// --- Neural hole filling: on/off + model picker (one model in memory at a time) ---
					ImGui::SameLine();
					ImGui::BeginDisabled(!NeuralNet::is_loaded());
					ImGui::Checkbox("Use NN", &CuRastSettings::useNN);
					ImGui::EndDisabled();

					ImGui::SameLine();
					ImGui::SetNextItemWidth(320.0f);
					static vector<string> nnModels;
					string currentModel = NeuralNet::is_loaded()
						? std::filesystem::path(NeuralNet::loaded_path).stem().string()
						: string("(none)");
					if(ImGui::BeginCombo("Model##nn", currentModel.c_str())){
						// Rescan the models folder every time the list is opened
						if(ImGui::IsWindowAppearing()){
							nnModels = NeuralNet::list_models();
						}
						if(ImGui::Selectable("(none) - free GPU memory", !NeuralNet::is_loaded())){
							NeuralNet::switch_model("");
							CuRastSettings::useNN = false;
						}
						for(const string& path : nnModels){
							bool isCurrent = (path == NeuralNet::loaded_path);
							string label = std::filesystem::path(path).stem().string();
							if(ImGui::Selectable(label.c_str(), isCurrent) && !isCurrent){
								// Frees the current model first, then loads this one
								CuRastSettings::useNN = NeuralNet::switch_model(path);
							}
							if(isCurrent){
								ImGui::SetItemDefaultFocus();
							}
						}
						if(nnModels.empty()){
							ImGui::TextDisabled("no .pt files in '%s'", NeuralNet::models_dir.c_str());
						}
						ImGui::EndCombo();
					}
					if(NeuralNet::is_loaded() && ImGui::IsItemHovered()){
						ImGui::SetTooltip("%s", NeuralNet::settings.summary().c_str());
					}
					if(!NeuralNet::last_error.empty()){
						ImGui::SameLine();
						ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.35f, 1.0f), "load failed");
						if(ImGui::IsItemHovered()){
							ImGui::SetTooltip("%s", NeuralNet::last_error.c_str());
						}
					}

					// Lower pyramid levels are rendered only when the active model reads them
					NeuralNet::sync_rendering_settings();
				}
				#endif

				{ // Rendering budgets, changed on demand (see `GpuVersion::renderingBudgets')
					// Shown in millions; a budget never goes above the capacity allocated at startup
					// (the size of the host rendering buffers), the next visibility update uses it
					auto budgetSlider = [&](const char* label, uint32_t& value, uint32_t capacity, const char* tooltip){
						float millions = float(std::min(value, capacity)) / 1'000'000.0f;
						const float max_millions = float(capacity) / 1'000'000.0f;
						ImGui::SetNextItemWidth(150.0f);
						ImGui::BeginDisabled(capacity == 0);
						if(ImGui::SliderFloat(label, &millions, 0.0f, max_millions, "%.2f M", ImGuiSliderFlags_AlwaysClamp)){
							// (the end of the slider is exactly the capacity, whatever the float rounding)
							const double requested = (millions >= max_millions) ? double(capacity) : std::round(double(millions) * 1'000'000.0);
							value = static_cast<uint32_t>(std::clamp(requested, 0.0, double(capacity)));
						}
						ImGui::EndDisabled();
						if(ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)){
							ImGui::SetTooltip("%s\nIn use: %u, capacity: %u (allocated at startup)", tooltip, std::min(value, capacity), capacity);
						}
					};

					GpuVersion::RenderingBudgets& budgets = GpuVersion::renderingBudgets;
					budgetSlider("Cut points##budget", budgets.points, OocSimLodSettings::MAX_NB_RENDERED_POINTS,
						"Points budget of the nodes of the cut (drawn from the host rendering buffers)");
					ImGui::SameLine();
					budgetSlider("Large points##budget", budgets.large_points, OocSimLodSettings::MAX_NB_RENDERED_LARGE_POINTS,
						"Points budget of the large nodes (above the cut)");

					budgetSlider("Cut voxels##budget", budgets.voxels, OocSimLodSettings::MAX_NB_RENDERED_VOXELS,
						"Voxels budget of the nodes of the cut");
					ImGui::SameLine();
					budgetSlider("Side voxels##budget", budgets.side_voxels, OocSimLodSettings::MAX_NB_RENDERED_SIDE_VOXELS,
						"Voxels budget of the out-of-view fallback (voxels of the large nodes in the octants outside the view)");
					ImGui::SameLine();
					if(ImGui::Button("Max##budget")){
						budgets.points = OocSimLodSettings::MAX_NB_RENDERED_POINTS;
						budgets.large_points = OocSimLodSettings::MAX_NB_RENDERED_LARGE_POINTS;
						budgets.voxels = OocSimLodSettings::MAX_NB_RENDERED_VOXELS;
						budgets.side_voxels = OocSimLodSettings::MAX_NB_RENDERED_SIDE_VOXELS;
					}
					if(ImGui::IsItemHovered()){ ImGui::SetTooltip("Set every budget back to its capacity"); }
				}
				endSection();

			}

			{ // Appearance
				ImGui::TableSetColumnIndex(2);

				startSection("Appearance");

				// Point / voxel colors: one mode at a time (see `CColorMode')
				ImGui::Text("Attribute: ");
				ImGui::SameLine();
				ImGui::RadioButton("Color##colorMode", &CuRastSettings::colorMode, int(ColorModeOriginal));
				if(ImGui::IsItemHovered()) ImGui::SetTooltip("Colors of the points and of the voxels");
				ImGui::SameLine();
				ImGui::RadioButton("Voxel debug##colorMode", &CuRastSettings::colorMode, int(ColorModeVoxelDebug));
				if(ImGui::IsItemHovered()) ImGui::SetTooltip("Debug colors of the voxels and of the points, per source");
				ImGui::SameLine();
				ImGui::RadioButton("Node##colorMode", &CuRastSettings::colorMode, int(ColorModeNode));
				if(ImGui::IsItemHovered()) ImGui::SetTooltip("One color per octree node (points and voxels)\nGrey: points not in the octree yet (overview, loaded batches)");
				ImGui::SameLine();
				ImGui::RadioButton("Level##colorMode", &CuRastSettings::colorMode, int(ColorModeLevel));
				if(ImGui::IsItemHovered()) ImGui::SetTooltip("One color per octree level (points and voxels)\nGrey: points not in the octree yet (overview, loaded batches)");
				ImGui::SameLine();
				ImGui::RadioButton("Overview per file##colorMode", &CuRastSettings::colorMode, int(ColorModeOverviewFile));
				if(ImGui::IsItemHovered()) ImGui::SetTooltip("One color per dropped file for its overview points (one point per LAZ chunk);\nvoxels and every other point keep their colors");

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

			{ // Overview: File Explorer window, camera on the overview, settings of the next drops, overview
			  // surface (see `LoaderGpuVersion::overviewToolbarUi')
				ImGui::TableSetColumnIndex(3);

				startSection("Overview");
				LoaderGpuVersion::overviewToolbarUi();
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